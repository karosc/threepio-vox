"""Single-model Wyoming server for both Synthesize and incremental Assist requests."""

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from time import monotonic

from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.error import Error
from wyoming.event import async_read_event, async_write_event
from wyoming.info import Attribution, Describe, Info, TtsProgram, TtsVoice
from wyoming.ping import Ping, Pong
from wyoming.tts import (
    Synthesize,
    SynthesizeChunk,
    SynthesizeStart,
    SynthesizeStop,
    SynthesizeStopped,
)

from .engine import RATE
from .speech import Sentences

LOG = logging.getLogger("threepio")
FORMAT = {"rate": RATE, "width": 2, "channels": 1}
CREDIT = Attribution("VoXtream3", "https://huggingface.co/herimor/voxtream3")


def discovery(name):
    voice = TtsVoice(
        name=name,
        description=name,
        languages=["en"],
        installed=True,
        version="3.0",
        attribution=CREDIT,
    )
    return Info(
        tts=[
            TtsProgram(
                name="threepio-vox",
                description="Threepio Vox",
                attribution=CREDIT,
                installed=True,
                version="0.3.0",
                supports_synthesize_streaming=True,
                voices=[voice],
            )
        ]
    )


class Request:
    def __init__(self, streaming):
        self.streaming = streaming
        self.splitter = Sentences()
        self.parts = asyncio.Queue(maxsize=256)

    def feed(self, fragment, final=False):
        for part in self.splitter.feed(fragment, final):
            self.parts.put_nowait(part)
        if final:
            self.parts.put_nowait(None)


class Service:
    def __init__(self, voice, pool, name):
        self.voice, self.pool, self.name = voice, pool, name
        self.info = discovery(name)
        self.lock = asyncio.Lock()
        self.pending = 0

    async def synthesize(self, req, send):
        loop = asyncio.get_running_loop()
        start = monotonic()
        frames, first = 0, None
        try:
            await send(AudioStart(**FORMAT))
            while True:
                async with asyncio.timeout(30):
                    part = await req.parts.get()
                if part is None:
                    break
                # Never hold the model while waiting on the next LLM text fragment.
                async with self.lock:
                    stream = self.voice.chunks(part)
                    before = frames
                    try:
                        while True:
                            pcm = await loop.run_in_executor(
                                self.pool, next, stream, None
                            )
                            if pcm is None:
                                break
                            await send(AudioChunk(audio=pcm, **FORMAT))
                            if first is None:
                                first = monotonic() - start
                            frames += len(pcm) // 2
                    finally:
                        await loop.run_in_executor(self.pool, stream.close)
                    if before == frames:
                        raise RuntimeError("Empty model output")
            if not frames:
                await send(Error("Expected speech", code="invalid-text"))
                return
            await send(AudioStop())
            if req.streaming:
                await send(SynthesizeStopped())
            LOG.info(
                "First %.3fs, total %.3fs, audio %.3fs",
                first,
                monotonic() - start,
                frames / RATE,
            )
        except Exception as exc:  # noqa: BLE001 - isolate library failures to this request
            LOG.warning("Synthesis failed (%s)", type(exc).__name__)
            with suppress(OSError, TimeoutError):
                await send(Error("Could not synthesize", code="synthesis-failed"))

    async def client(self, reader, writer):
        task, request = None, None

        async def send(message):
            async with asyncio.timeout(5):
                await async_write_event(message.event(), writer)

        async def cancel():
            if task and not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task

        def release(_):
            self.pending -= 1

        try:
            while True:
                async with asyncio.timeout(300):
                    event = await async_read_event(reader)
                if event is None:
                    break
                kind = event.type
                if Describe.is_type(kind):
                    await send(self.info)
                elif Ping.is_type(kind):
                    await send(Pong(Ping.from_event(event).text))
                elif kind in ("cancel", "stop"):
                    await cancel()
                    await send(AudioStop())
                    if request is not None:
                        await send(SynthesizeStopped())
                    request = None
                elif request and (
                    SynthesizeChunk.is_type(kind) or Synthesize.is_type(kind)
                ):
                    # Home Assistant sends a legacy copy after the incremental text.
                    if Synthesize.is_type(kind) and request.splitter.count:
                        continue
                    request.feed(event.data["text"])
                elif request and SynthesizeStop.is_type(kind):
                    request.feed("", final=True)
                    request = None
                elif SynthesizeStart.is_type(kind) or Synthesize.is_type(kind):
                    if (task and not task.done()) or self.pending >= 8:
                        await send(Error("Busy", code="busy"))
                        continue
                    incremental = SynthesizeStart.is_type(kind)
                    msg = (SynthesizeStart if incremental else Synthesize).from_event(
                        event
                    )
                    if msg.voice and msg.voice.name not in (None, "", self.name):
                        await send(Error("Unknown voice", code="invalid-voice"))
                        continue
                    req = Request(incremental)
                    if incremental:
                        request = req
                    else:
                        req.feed(msg.text, final=True)
                        if req.parts.qsize() == 1:
                            raise ValueError("Empty text")
                    self.pending += 1
                    task = asyncio.create_task(self.synthesize(req, send))
                    task.add_done_callback(release)
                else:
                    await send(Error("Unsupported message", code="unsupported"))
        except (ValueError, KeyError, AttributeError, TypeError, asyncio.QueueFull):
            await cancel()
            with suppress(OSError, TimeoutError):
                await send(Error("Invalid input", code="invalid-text"))
        except (OSError, TimeoutError):
            pass
        finally:
            await cancel()
            writer.close()


async def serve(factory, host, port, name, announce=None):
    loop = asyncio.get_running_loop()
    with ThreadPoolExecutor(max_workers=1) as pool:

        def warmup():
            LOG.info("Loading voice and warming up")
            voice = factory()
            if not sum(map(len, voice.chunks("The kettle is ready."))):
                raise ValueError("Warmup returned no audio")
            return voice

        service = Service(None, pool, name)
        async with await asyncio.start_server(
            service.client, host, port, start_serving=False
        ) as tcp:
            service.voice = await loop.run_in_executor(pool, warmup)
            await tcp.start_serving()
            LOG.info("Ready on %s:%s", host, port)
            if announce:
                await asyncio.to_thread(announce, port)
            await tcp.serve_forever()
