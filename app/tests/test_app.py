import asyncio
import hashlib
import json
import unittest
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import soundfile as sf
from threepio_vox import assets, cli, server
from threepio_vox.effects import Double, output_gain, tempo
from threepio_vox.speech import Sentences, wav
from threepio_vox.training import FORMAT, apply_adapter, dataset, digest
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.client import AsyncTcpClient
from wyoming.error import Error
from wyoming.tts import (
    Synthesize,
    SynthesizeChunk,
    SynthesizeStart,
    SynthesizeStop,
    SynthesizeStopped,
    SynthesizeVoice,
)


class Fake:
    def __init__(self):
        self.texts = []

    def chunks(self, text):
        self.texts.append(text)
        yield b"\x01\x00" * 16


class Offline(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)

    def test_duplicate_clips_rejected(self):
        ref = self.root / "ref.wav"
        sf.write(ref, np.ones(24000) * 0.05, 24000)
        for s in ("train", "valid"):
            (self.root / s).mkdir()
            sf.write(self.root / s / "one.wav", np.ones(24000) * 0.1, 24000)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            dataset(self.root, ref)

    def test_adapter_bound_to_prompt_and_model(self):
        from types import SimpleNamespace

        import torch
        from safetensors.torch import save_file

        ref = self.root / "reference.wav"
        ref.write_bytes(b"first prompt")
        path = self.root / "adapter.safetensors"
        model = SimpleNamespace(spk_emb_proj=torch.nn.Linear(2, 3, bias=False))
        expected = torch.ones_like(model.spk_emb_proj.weight)
        meta = {
            "format": FORMAT,
            "base": assets.HASHES[assets.FULL],
            "reference": digest(ref),
        }
        save_file({"projection": expected}, path, metadata=meta)
        apply_adapter(model, path, ref)
        torch.testing.assert_close(model.spk_emb_proj.weight, expected)
        ref.write_bytes(b"second prompt")
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            apply_adapter(model, path, ref)
        meta.update(reference=digest(ref), base="other")
        save_file({"projection": expected}, path, metadata=meta)
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            apply_adapter(model, path, ref)
        meta.update(base=assets.HASHES[assets.FULL])
        save_file({"projection": expected * torch.nan}, path, metadata=meta)
        with self.assertRaisesRegex(ValueError, "Invalid"):
            apply_adapter(model, path, ref)
        torch.testing.assert_close(model.spk_emb_proj.weight, expected)

    def test_assets_offline_and_corruption(self):
        src, dst = self.root / "src", self.root / "dst"
        src.mkdir()
        (src / "test").write_bytes(b"example")
        with patch.object(
            assets, "HASHES", {"test": hashlib.sha256(b"example").hexdigest()}
        ):
            with self.assertRaises(FileNotFoundError):
                assets.fetch(dst, offline=True)
            assets.fetch(dst, source=src)
            assets.fetch(dst, offline=True)
            (dst / "test").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                assets.fetch(dst, source=src)
            self.assertEqual((dst / "test").read_bytes(), b"changed")

    def test_reference_explicit(self):
        names = set(assets.names())
        self.assertNotIn(assets.FULL, names)
        self.assertNotIn(assets.REF, names)
        self.assertEqual(
            names | {assets.FULL, assets.REF}, set(assets.names(True, True))
        )
        self.assertTrue(
            all(assets.url(k).startswith("https://") for k in assets.HASHES)
        )

    def test_ha_manifest_and_discovery_stay_in_sync(self):
        import tomllib

        import yaml

        app = Path(__file__).resolve().parents[1]
        cfg = yaml.safe_load((app / "config.yaml").read_text(encoding="utf8"))
        ui = yaml.safe_load((app / "translations/en.yaml").read_text(encoding="utf8"))
        project = tomllib.loads((app / "pyproject.toml").read_text(encoding="utf8"))
        self.assertEqual(cfg["version"], project["project"]["version"])
        self.assertEqual(cfg["version"], server.discovery(cli.NAME).tts[0].version)
        self.assertEqual(cfg["schema"].keys(), cfg["options"].keys())
        self.assertEqual(cfg["schema"].keys(), ui["configuration"].keys())
        self.assertIn("wyoming", cfg["discovery"])
        self.assertIsNone(cfg["ports"]["10200/tcp"])
        self.assertFalse(cfg["options"]["published_reference"])
        self.assertFalse(cfg["options"]["use_adapter"])
        self.assertEqual(cfg["options"]["gain_db"], 0)
        self.assertEqual(cfg["options"]["speed"], 1.0)
        self.assertEqual(cfg["schema"]["speed"], "float(0.8,1.2)")
        self.assertEqual(cfg["options"]["voice_name"], cli.NAME)
        for path in ("Dockerfile", "uv.lock", "DOCS.md", "src/threepio_vox/cli.py"):
            self.assertTrue((app / path).is_file(), path)

    def test_stateful_effect(self):
        x = np.random.default_rng(20).normal(0, 0.12, 9200)
        fx = Double()
        chunks = np.concatenate([fx.process(v) for v in np.array_split(x, 9)])
        np.testing.assert_allclose(chunks, Double().process(x), atol=1e-6)
        self.assertLess(abs(chunks).max(), 1)
        self.assertFalse(Double().process(np.zeros(400)).any())

    def test_ha_options(self):
        with patch.object(assets, "fetch") as fetch:
            with self.assertRaises(ValueError):
                cli.ha_voice(self.root, {}, self.root)
            opts = {
                "published_reference": True,
                "download_models": False,
                "effect": "dry",
                "gain_db": 3,
            }
            factory = cli.ha_voice(self.root, opts, self.root)
            self.assertEqual(factory.keywords["effect"], "dry")
            self.assertEqual(factory.keywords["gain_db"], 3)
            self.assertEqual(factory.keywords["speed"], 1.0)
            fetch.assert_called_once_with(self.root, published=True, offline=True)
            opts["speed"] = 0.9
            self.assertEqual(
                cli.ha_voice(self.root, opts, self.root).keywords["speed"], 0.9
            )
            opts["use_adapter"] = True
            with self.assertRaises(ValueError):
                cli.ha_voice(self.root, opts, self.root)

    def test_tempo_streaming_duration_pitch_and_tail(self):
        rate = 24000
        x = np.sin(2 * np.pi * 220 * np.arange(rate * 2) / rate).astype(np.float32)
        chunks = np.array_split(x, 25)
        self.assertIs(next(tempo(chunks, 1.0)), chunks[0])
        for speed in (0.8, 0.9, 0.95, 1.1, 1.2):
            with self.subTest(speed=speed):
                source = iter(chunks)
                result = tempo(source, speed)
                first = next(result)
                self.assertIs(next(source), chunks[1])
                self.assertTrue(len(first))
                result.close()
                y = np.concatenate(list(tempo(chunks, speed)))
                self.assertAlmostEqual(len(y) / rate, 2 / speed, delta=0.03)
                peak = np.argmax(np.abs(np.fft.rfft(y))) * rate / len(y)
                self.assertAlmostEqual(peak, 220, delta=1)
                self.assertGreater(np.max(np.abs(y[-240:])), 0.8)
                single = np.concatenate(list(tempo([x], speed)))
                np.testing.assert_array_equal(single, y)
        self.assertEqual(list(tempo([], 0.9)), [])

    def test_speed_options(self):
        from threepio_vox.engine import Voice

        for invalid in (0, 0.79, 1.21, float("nan"), float("inf"), True, None):
            with self.assertRaisesRegex(ValueError, "Speed"):
                Voice(self.root, self.root, speed=invalid)
        self.assertEqual(cli.parse(["serve", "--speed", "0.9"]).speed, 0.9)
        self.assertEqual(cli.parse(["say", "Hi", "-o", "x.wav"]).speed, 1)

    def test_ha_speed_reaches_pcm_and_resets_between_phrases(self):
        from unittest.mock import Mock

        generator = Mock()
        tone = np.sin(np.arange(1920) * (2 * np.pi * 220 / 24000)).astype(np.float32)
        generator.generate_stream.return_value = [(0.1 * tone, None)] * 25
        opts = {"published_reference": True, "speed": 0.9}
        with (
            patch.object(assets, "fetch"),
            patch("threepio_vox.engine.check_audio"),
            patch("threepio_vox.engine.load", return_value=generator),
        ):
            voice = cli.ha_voice(self.root, opts, self.root)()
            interrupted = voice.chunks("Test.")
            self.assertTrue(next(interrupted))
            interrupted.close()
            pcm = b"".join(voice.chunks("Test."))
            self.assertAlmostEqual(len(pcm) / 48000, 2 / 0.9, delta=0.03)
            self.assertEqual(pcm, b"".join(voice.chunks("Test.")))

    def test_gain_is_continuous_and_limited(self):
        x = np.linspace(-1, 1, 1001, dtype=np.float32)
        self.assertIs(output_gain(x, 0), x)
        np.testing.assert_allclose(output_gain(x, -6), x * 10 ** (-6 / 20))
        self.assertAlmostEqual(output_gain(x, 3)[550], 0.1 * 10 ** (3 / 20))
        boosted = output_gain(x, 12)
        self.assertLess(abs(boosted).max(), 1)
        self.assertTrue(np.all(np.diff(boosted) >= 0))
        parts = [output_gain(part, 12) for part in np.array_split(x, 13)]
        np.testing.assert_array_equal(np.concatenate(parts), boosted)
        for invalid in (-19, 13, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                output_gain(x, invalid)

    def test_voice_applies_gain_before_pcm(self):
        from unittest.mock import Mock

        from threepio_vox.engine import Voice

        source = np.array([0.1, -0.1, 0, 1, -1], dtype=np.float32)
        generator = Mock()
        generator.generate_stream.return_value = [(source, None)]
        with (
            patch("threepio_vox.engine.check_audio"),
            patch("threepio_vox.engine.load", return_value=generator),
        ):
            for effect in ("double", "dry"):
                voice = Voice(self.root, self.root, effect=effect, gain_db=6)
                pcm = b"".join(voice.chunks("Test."))
                raw = Double().process(source) if effect == "double" else source
                expected = np.rint(output_gain(raw, 6) * 32767).astype("<i2")
                self.assertEqual(pcm, expected.tobytes())
        self.assertEqual(cli.parse(["serve", "--gain-db", "3"]).gain_db, 3)
        self.assertEqual(cli.parse(["say", "Hello", "-o", "x.wav"]).gain_db, 0)

    def test_discovery_request(self):
        with (
            patch.dict("os.environ", SUPERVISOR_TOKEN="local-test"),
            patch("threepio_vox.cli.urllib.request.urlopen") as url,
        ):
            url.return_value.__enter__.return_value.read.return_value = (
                b'{"result":"ok"}'
            )
            cli.announce(10200)
            req = url.call_args.args[0]
            self.assertEqual(req.full_url, "http://supervisor/discovery")
            self.assertEqual(req.get_method(), "POST")
            self.assertEqual(req.get_header("Authorization"), "Bearer local-test")
            message = json.loads(req.data)
            self.assertEqual(message["service"], "wyoming")
            self.assertEqual(message["config"]["port"], 10200)

    def test_wav_header_and_overwrite(self):
        path = self.root / "out.wav"
        wav(Fake(), "A test.", path)
        with wave.open(str(path)) as f:
            self.assertEqual(f.getparams()[:4], (1, 2, 24000, 16))
        with self.assertRaises(FileExistsError):
            wav(Fake(), "Again", path)

    def test_text_limits(self):
        s = Sentences()
        self.assertEqual(list(s.feed("The temperature is 23.")), [])
        self.assertEqual(
            list(s.feed("5 degrees. Dr. Jones is here.", True)),
            ["The temperature is 23.5 degrees.", "Dr. Jones is here."],
        )
        self.assertEqual("".join(Sentences().feed("a" * 3000, True)), "a" * 3000)
        with self.assertRaises(ValueError):
            list(Sentences().feed("a" * 3001))


class Protocol(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.voice = Fake()
        pool = self.enterContext(ThreadPoolExecutor(max_workers=1))
        self.service = server.Service(self.voice, pool, "voice")
        tcp = await asyncio.start_server(self.service.client, "127.0.0.1", 0)
        await self.enterAsyncContext(tcp)
        self.port = tcp.sockets[0].getsockname()[1]

    def connect(self):
        return AsyncTcpClient("127.0.0.1", self.port, read_timeout=3)

    async def test_invalid_input(self):
        for msg, code in [
            (Synthesize(" "), "invalid-text"),
            (Synthesize("a" * 3001), "invalid-text"),
            (Synthesize("Test", voice=SynthesizeVoice(name="bad")), "invalid-voice"),
        ]:
            async with self.connect() as c:
                await c.write_event(msg.event())
                self.assertEqual(Error.from_event(await c.read_event()).code, code)
        self.assertFalse(self.voice.texts)

    async def test_incremental_duplicate_and_interleaving(self):
        async with self.connect() as a, self.connect() as b:
            first = "The gate is open."
            for msg in (SynthesizeStart(), SynthesizeChunk(first)):
                await a.write_event(msg.event())
            for kind in (AudioStart, AudioChunk):
                self.assertTrue(kind.is_type((await a.read_event()).type))
            await b.write_event(Synthesize("Another caller.").event())
            for kind in (AudioStart, AudioChunk, AudioStop):
                self.assertTrue(kind.is_type((await b.read_event()).type))
            for msg in (
                SynthesizeChunk(" Done."),
                Synthesize(first + " Done."),
                SynthesizeStop(),
            ):
                await a.write_event(msg.event())
            for kind in (AudioChunk, AudioStop, SynthesizeStopped):
                self.assertTrue(kind.is_type((await a.read_event()).type))
        self.assertEqual(self.voice.texts, [first, "Another caller.", "Done."])
