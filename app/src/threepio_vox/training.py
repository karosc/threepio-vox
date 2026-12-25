"""Optional speaker-projection adaptation on masked audio prompts for VoXtream3."""

import gc
import hashlib
import json
import math
import random

from . import assets
from .engine import check_audio, prepare

FORMAT = "threepio-vox-speaker-v1"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def apply_adapter(model, path, reference):
    import torch
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if (
            meta.get("format") != FORMAT
            or meta.get("base") != assets.HASHES[assets.FULL]
            or meta.get("reference") != digest(reference)
            or f.keys() != ["projection"]
        ):
            raise ValueError("Incompatible adapter or different reference recording")
        w = f.get_tensor("projection")
    weight = model.spk_emb_proj.weight
    if (
        w.shape != weight.shape
        or w.dtype != torch.float32
        or not torch.isfinite(w).all()
    ):
        raise ValueError("Invalid speaker projection")
    with torch.no_grad():
        weight.copy_(w)


def dataset(folder, reference):
    """Deterministic clip split. Reject exact duplicates including the inference prompt."""
    used = {digest(reference)}
    result = {}
    for split in ("train", "valid"):
        paths = sorted((folder / split).glob("*.wav"))
        if not paths:
            raise ValueError(f"Add clean WAV files to {split}/")
        for path in paths:
            check_audio(path)
            key = digest(path)
            if key in used:
                raise ValueError(f"Duplicate or reference audio in {split}/")
            used.add(key)
        result[split] = paths
    return result


def encode(home, reference, splits, threads):
    """Use exactly the same speaker conditioning and codec as synthesis."""
    cfg, _, speaker_fn, codec = prepare(home, 5, threads, training=True)
    import logging
    from unittest.mock import patch

    import torch
    from voxtream.utils.generator import setup
    from voxtream.utils.generator.prompt import encode_prompt_audio

    with patch.object(setup, "hf_hub_download", codec):
        mimi = setup.load_mimi_model(cfg, "cpu", torch.float32, cfg.num_codebooks)
    encoder = speaker_fn(cfg, "cpu", torch.float32)

    def prompt(path):
        return encode_prompt_audio(
            path.resolve(),
            cfg,
            logging.getLogger("vox"),
            "cpu",
            torch.float32,
            mimi,
            encoder,
            None,
            None,
            normalize_loudness=cfg.normalize_prompt_loudness,
        )

    _, speaker = prompt(reference)
    codes = {
        s: [prompt(p)[0].detach().cpu().clone() for p in paths]
        for s, paths in splits.items()
    }
    return cfg, speaker.detach().cpu().clone(), codes


def acoustic_loss(model, vocab, cfg, speaker, codes):
    import torch
    from voxtream.utils.generator.prompt import delay_audio_tokens

    # Mask text as for a normal acoustic prompt. The target is the next delayed
    # acoustic frame. Append padding so the last frame receives supervision too.
    delay = cfg.audio_delay_frames
    padded = torch.nn.functional.pad(codes, (0, delay), value=cfg.audio_pad_token)
    audio = delay_audio_tokens(padded, cfg.audio_pad_token, delay, "cpu")
    frames = audio.shape[-1] - 1
    phones = torch.as_tensor(vocab.prompt_tokens(frames), dtype=torch.long)[None]
    idx = (
        torch.arange(frames).view(1, frames, 1).expand(-1, -1, cfg.num_phones_per_frame)
    )
    _, out, sampled = model(
        phones,
        idx,
        audio,
        spk_embeddings=speaker,
        language_ids=torch.tensor([model.language_id("en")]),
    )
    targets = audio[:, 1:, 1:][:, :, sampled]
    return model.mog_loss(out, targets)["loss"]


def train(home, reference, folder, output, *, epochs=3, lr=0.0001, seed=42, threads=4):
    if not 1 <= epochs <= 100 or not 0 < lr <= 0.01:
        raise ValueError("Expected 1–100 epochs and learning rate in (0, 0.01]")
    if output.suffix != ".safetensors":
        raise ValueError("Choose a new .safetensors file")
    report = output.with_suffix(".json")
    if output.exists() or report.exists():
        raise FileExistsError("Choose a new adapter name")
    check_audio(reference)
    splits = dataset(folder, reference)
    print("Encoding training and validation recordings", flush=True)
    cfg, speaker, codes = encode(home, reference, splits, threads)
    gc.collect()
    import torch
    from safetensors.torch import save
    from voxtream.utils.generator.setup import (
        build_generator_model,
        load_generator_weights,
    )

    print("Loading the full precision checkpoint", flush=True)
    from unittest.mock import patch

    import voxtream.model as architecture

    # Only the prefix up to the longest masked prompt is ever indexed here.
    # Allocating the pretraining-length square masks wastes gigabytes on Windows.
    limit = (
        max(c.shape[-1] for group in codes.values() for c in group)
        + cfg.audio_delay_frames
    )
    phone_masks = architecture.create_dynamic_la_masks
    causal_mask = architecture.create_mask
    with (
        patch.object(
            architecture,
            "create_dynamic_la_masks",
            lambda la, width, length: phone_masks(la, width, min(limit, length)),
        ),
        patch.object(
            architecture,
            "create_mask",
            lambda length, width: causal_mask(
                min(max(limit, cfg.num_codebooks), length), width
            ),
        ),
    ):
        model, vocab, path = build_generator_model(cfg)
    model.load_state_dict(load_generator_weights(cfg, path, model.config), strict=True)
    model.eval().requires_grad_(False)
    # Evaluate every frame, removing the stochastic frame subsampling used in pretraining.
    model.config.amortization_divisor = 1
    weight = model.spk_emb_proj.weight
    weight.requires_grad_(True)
    optim = torch.optim.AdamW([weight], lr=lr, weight_decay=0)
    rng = random.Random(seed)
    torch.manual_seed(seed)
    history = []

    @torch.no_grad()
    def validate():
        values = [
            float(acoustic_loss(model, vocab, cfg, speaker, c)) for c in codes["valid"]
        ]
        if not all(map(math.isfinite, values)):
            raise ValueError("Nonfinite validation loss")
        return sum(values) / len(values)

    print("Evaluating baseline", flush=True)
    baseline = validate()
    print(f"Initial validation loss {baseline:.5f}", flush=True)
    best = math.inf
    for epoch in range(1, epochs + 1):
        rng.shuffle(codes["train"])
        total = 0
        for c in codes["train"]:
            optim.zero_grad(set_to_none=True)
            loss = acoustic_loss(model, vocab, cfg, speaker, c)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_([weight], 1.0, error_if_nonfinite=True)
            optim.step()
            total += loss.item()
        score = validate()
        history.append(
            {"epoch": epoch, "train": total / len(codes["train"]), "valid": score}
        )
        print(f"Epoch {epoch} validation loss {score:.5f}", flush=True)
        if score < best:
            best, chosen, snapshot = score, epoch, weight.detach().clone()
    metadata = {
        "format": FORMAT,
        "base": assets.HASHES[assets.FULL],
        "reference": digest(reference),
    }
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("xb") as f:
        f.write(save({"projection": snapshot}, metadata=metadata))
    with report.open("x", encoding="utf8") as f:
        json.dump(
            {
                "epochs": history,
                "seed": seed,
                "lr": lr,
                "baseline": baseline,
                "chosen": chosen,
                "samples": {k: len(v) for k, v in codes.items()},
                "improved": best < baseline,
            },
            f,
            indent=2,
        )
    if best >= baseline:
        print("Validation did not improve. Keep the base voice.")
