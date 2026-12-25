"""One offline CPU model per process. Call from a single inference thread."""

import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

from . import assets

RATE = 24000


def check_audio(path):
    import soundfile as sf

    with sf.SoundFile(path) as f:
        if f.format not in ("WAV", "WAVEX") or not 1 <= len(f) / f.samplerate <= 20:
            raise ValueError("Use a WAV between 1 and 20 seconds.")
        if f.channels > 2 or f.samplerate > 192000:
            raise ValueError("Use mono or stereo WAV up to 192 kHz.")
        import numpy as np

        x = f.read(dtype="float32", always_2d=True).mean(axis=1)
        if not np.isfinite(x).all() or np.max(np.abs(x)) < 0.002:
            raise ValueError("The recording contains invalid or silent audio.")


def bundled_phonemizer():
    from voxtream.utils.text import phonemizer as phon

    lib = phon._LibESpeak.bundled()
    if not lib or not lib.has_voice("en-us"):
        raise RuntimeError("Missing bundled English eSpeak NG")
    phon._LibESpeak._shared = lib
    phon.ESpeak._ESPEAK_LIB = "espeak-ng"
    phon.ESpeak.is_available = staticmethod(lambda: lib.has_voice("en-us"))
    phon.ESpeak.version = lambda self: lib.version
    phon.get_espeakng_version = lambda: lib.version
    phon.ESpeak._SUPPORTED_LANGS_BACKEND = "espeak-ng"
    phon.ESpeak._SUPPORTED_LANGS = {
        k: k for k in ("en", "en-us", "en-gb") if lib.has_voice(k)
    }


def prepare(home, gguf_threads, torch_threads, training=False, verified=False):
    os.environ.update(
        CUDA_VISIBLE_DEVICES="-1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        OMP_NUM_THREADS=str(torch_threads),
        MKL_NUM_THREADS=str(torch_threads),
    )
    home = home.resolve()
    if not verified:
        assets.fetch(home, training=training, offline=True)
    import torch

    torch.set_num_threads(torch_threads)
    # g2p_en tries to download NLTK corpora when imported. This engine uses
    # eSpeak NG exclusively, so no NLTK data or outbound request is needed.
    with patch("nltk.download", return_value=False):
        import voxtream.generator as vox
    from voxtream.resources import find_file

    if not training:
        bundled_phonemizer()

    def speaker(config, device, dtype):
        # Import the verified, pinned pure Python speaker encoder from its source archive.
        sys.path.insert(0, str(home / "redim.zip" / ("redimnet2-" + assets.REDIM)))
        try:
            from redimnet2 import ReDimNet2Wrap
        finally:
            sys.path.pop(0)
        state = torch.load(
            home / "redimnet-speaker.pt", map_location="cpu", weights_only=True
        )
        module = ReDimNet2Wrap(**state["model_config"])
        module.load_state_dict(state["state_dict"], strict=True)
        return module.to(device=device, dtype=dtype).eval()

    def config(name):
        return json.loads(
            Path(find_file(f"configs/{name}.json")).read_text(encoding="utf8")
        )

    cfg = config("generator")
    cfg.update(
        model_repo=str(home / "voxtream3"),
        gguf=True,
        cache_prompt=False,
        max_audio_length_ms=15000,
        cpu_threads=gguf_threads,
    )

    def codec(repo, name):
        if repo != cfg["mimi_repo"] or name != cfg["mimi_name"]:
            raise ValueError("Unexpected codec")
        return str(home / assets.MIMI)

    return vox.SpeechGeneratorConfig(**cfg), config("speaking_rate"), speaker, codec


def load(home, gguf_threads, torch_threads, verified=False):
    cfg, rates, speaker, codec = prepare(
        home, gguf_threads, torch_threads, verified=verified
    )
    import torch
    import voxtream.generator as vox
    from voxtream.utils.generator import setup

    # The upstream constructors normally contact Torch Hub and Hugging Face.
    # Limit replacement to construction and restore the original functions afterwards.
    with (
        patch.object(setup, "hf_hub_download", codec),
        patch.object(vox, "load_speaker_encoder", speaker),
        patch.object(
            vox, "configure_cpu_threads", lambda _: torch.set_num_threads(torch_threads)
        ),
    ):
        gen = vox.SpeechGenerator(cfg, rates)
    if not gen.gguf or gen.config.mimi_sr != RATE or torch.cuda.is_available():
        raise RuntimeError("Expected 24 kHz GGUF on CPU")
    return gen


class Voice:
    def __init__(
        self,
        home,
        reference,
        *,
        gguf_threads=5,
        torch_threads=4,
        effect="double",
        gain_db=0,
        speed=1.0,
        adapter=None,
        verified=False,
    ):
        if not -18 <= gain_db <= 12:
            raise ValueError("Gain must be between -18 and +12 dB")
        self.gain_db = gain_db
        if (
            isinstance(speed, bool)
            or not isinstance(speed, (int, float))
            or not 0.8 <= speed <= 1.2
        ):
            raise ValueError("Speed must be between 0.80 and 1.20")
        self.speed = speed
        check_audio(reference)
        self.reference = reference.resolve()
        self.generator = load(home, gguf_threads, torch_threads, verified=verified)
        if adapter:
            from .training import apply_adapter

            apply_adapter(self.generator.model, adapter, self.reference)
        self.prompt = self.generator.encode_prompt(self.reference)
        self.effect = effect

    def chunks(self, text):
        import numpy as np
        import torch

        from .effects import Double, output_gain, tempo

        def raw_frames():
            for samples, _ in self.generator.generate_stream(
                prompt_audio_path=self.reference,
                prompt_encoding=self.prompt,
                text=text,
                language="en",
            ):
                if torch.is_tensor(samples):
                    samples = samples.detach().float().cpu().numpy()
                x = np.asarray(samples, dtype=np.float32).reshape(-1)
                if not len(x):
                    continue
                if not np.isfinite(x).all():
                    raise ValueError("Invalid model output")
                yield x

        fx = Double() if self.effect == "double" else None
        with torch.inference_mode():
            for x in tempo(raw_frames(), self.speed):
                if fx:
                    x = fx.process(x)
                x = output_gain(x, self.gain_db)
                yield np.rint(np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()
