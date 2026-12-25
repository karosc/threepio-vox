"""Check discovery, incremental synthesis, cancellation and reuse on a real endpoint."""

import argparse
import asyncio
import wave
from pathlib import Path
from time import monotonic

from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.client import AsyncTcpClient
from wyoming.event import Event
from wyoming.info import Describe, Info
from wyoming.tts import (
    Synthesize,
    SynthesizeChunk,
    SynthesizeStart,
    SynthesizeStop,
    SynthesizeStopped,
    SynthesizeVoice,
)


async def probe(host, port, output):
    async with AsyncTcpClient(host, port, connect_timeout=4, read_timeout=60) as c:

        async def send(message):
            await c.write_event(message.event())

        async def get(kind):
            event = await c.read_event()
            assert event and kind.is_type(event.type), event.type if event else "EOF"
            return event

        await send(Describe())
        program = Info.from_event(await get(Info)).tts[0]
        assert program.name == "threepio-vox" and program.supports_synthesize_streaming
        voice = SynthesizeVoice(name=program.voices[0].name)
        print("Discovered", voice.name, flush=True)
        start = monotonic()
        await send(SynthesizeStart(voice=voice))
        first, last = "The kettle is ready.", " Shall I turn on the lights?"
        for fragment in ("The ket", "tle is ready."):
            await send(SynthesizeChunk(text=fragment))
        fmt = AudioStart.from_event(await get(AudioStart))
        assert (fmt.rate, fmt.width, fmt.channels) == (24000, 2, 1)
        audio = [(await get(AudioChunk)).payload]
        arrivals = [monotonic() - start]
        print(f"First chunk before end of input in {arrivals[0]:.3f}s", flush=True)
        await send(SynthesizeChunk(text=last))
        await send(Synthesize(first + last, voice=voice))
        await send(SynthesizeStop())
        while True:
            event = await c.read_event()
            if AudioStop.is_type(event.type):
                break
            assert AudioChunk.is_type(event.type)
            arrivals.append(monotonic() - start)
            audio.append(event.payload)
        await get(SynthesizeStopped)
        assert len(audio) > 1 and all(
            a and len(a) % 2 == 0 and not a.startswith(b"RIFF") for a in audio
        )
        raw = b"".join(audio)
        assert any(raw)
        with output.open("xb") as f, wave.open(f, "wb") as w:
            w.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
            w.writeframes(raw)
        # The largest deficit is the initial buffer that would have prevented
        # starvation during this trace if playback started at the first chunk.
        delivered, buffer = 0, 0.0
        for arrival, chunk in zip(arrivals, audio, strict=True):
            buffer = max(buffer, arrival - arrivals[0] - delivered / 48000)
            delivered += len(chunk)
        print(
            f"{len(audio)} chunks, {len(raw) / 48000:.2f}s in {output}. "
            f"Last chunk at {arrivals[-1]:.3f}s, estimated extra playback buffer "
            f"{buffer:.3f}s",
            flush=True,
        )
        await send(Synthesize("Please turn on the kitchen lights. " * 5, voice=voice))
        await get(AudioStart)
        await get(AudioChunk)
        await c.write_event(Event(type="cancel"))
        while AudioChunk.is_type((event := await c.read_event()).type):
            pass
        assert AudioStop.is_type(event.type)
        await send(Synthesize("Right away, sir."))
        await get(AudioStart)
        await get(AudioChunk)
        while AudioChunk.is_type((event := await c.read_event()).type):
            pass
        assert AudioStop.is_type(event.type)
        print("Cancellation and default voice recovery passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10200)
    parser.add_argument("--output", type=Path, default=Path("probe.wav"))
    asyncio.run(probe(**vars(parser.parse_args())))
