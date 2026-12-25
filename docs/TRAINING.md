# Experimental speaker adaptation

Start with the [pretrained voice](../README.md). If you want to experiment with the sound, compare a few clean reference recordings first. The original 3.0 preset uses a single prompt and Double. You can reproduce it without any training clips.

## Prepare a pilot

Use recordings of one speaker that you have permission to process. Collect clearly audible lines with varied words and intonation. Remove music, effects, room noise, other voices and long silences. Keep word endings intact. Use WAV files between 1 and 20 seconds long, mono or stereo, up to 192 kHz. No transcripts are required.

Keep the inference prompt separate. Set aside validation recordings from different takes before training. The trainer rejects exact file duplicates, including the prompt. It cannot detect overlapping audio, differently encoded copies or speaker mistakes. Listen to each clip and reserve another set of fresh lines for your final listening comparison.

```text
private/
  reference.wav
  dataset/
    train/
      001.wav
      002.wav
    valid/
      101.wav
```

Each split needs at least one file. This layout is a smoke test. A few clips alone give little evidence about unfamiliar phrases. Put WAVs directly in the indicated folders using lowercase `.wav` extensions.

## Fit and evaluate

Run from the repository root after installing the project with uv. Training runs locally on the CPU. Stop any extra development servers if memory is limited.

```sh
uv run --project app --frozen threepio setup --training
uv run --project app --frozen threepio train private/dataset --epochs 3 --lr 0.0001 --seed 42 --output private/adapter.safetensors
```

The trainer encodes the prompt speaker with ReDimNet2 and each recording with Mimi. It loads the full VoXtream3 weights and freezes everything except `spk_emb_proj.weight`. Each step uses a clip's known acoustic history with masked text and optimizes the model's acoustic mixture-of-Gaussians loss using AdamW. This approach adapts the mapping from the speaker embedding. It does not teach pronunciations from transcripts or retrain the language model. See [training.py](../app/src/threepio_vox/training.py).

The trainer checks validation loss before the first update and after each epoch. It saves the best **trained** epoch and a JSON report next to it. Read `baseline`, `epochs`, `chosen` and `improved`. Keep the base voice if `improved` is false. A lower loss alone cannot establish likeness, clarity or reliability. Existing output files are protected. Pick a new name for every run.

## Listen before serving

```sh
uv run --project app --frozen threepio say "The lower gate is still open." --seed 81 --effect dry -o private/base-dry.wav
uv run --project app --frozen threepio say "The lower gate is still open." --seed 81 --effect dry --adapter private/adapter.safetensors -o private/fit-dry.wav
```

Repeat with `--effect double` and fresh output names. Vary the seed between pairs, keep the playback level fixed and compare short confirmations, numbers and longer replies. Listen for likeness, background noise, repeated syllables and cut-off endings. Have someone randomize the order if possible.

```sh
uv run --project app --frozen threepio serve --port 10201 --name my-test-voice --adapter private/adapter.safetensors
```

The GGUF runtime retains the speaker projection as a PyTorch tensor. It loads the optional projection at startup. Use the exact same reference file as during training, including when using `--reference`. The adapter records checksums of the reference and full checkpoint. The loader validates these, the format and tensor shape, type and finiteness. Only load trusted adapters. Keep both files private.

To revert, restart without `--adapter`. For the [Home Assistant app](../app/DOCS.md), turn off `use_adapter` and restart. No base checkpoint is modified.
