# Threepio Vox

[![Add Threepio Vox to Home Assistant](https://my.home-assistant.io/badges/supervisor_add_addon_repository.svg)](https://my.home-assistant.io/redirect/supervisor_add_addon_repository/?repository_url=https%3A%2F%2Fgithub.com%2Fkarosc%2Fthreepio-vox)

Generate English speech locally with [VoXtream3](https://huggingface.co/herimor/voxtream3). Use the CLI for a WAV, keep one voice warm on a Wyoming endpoint, or install the [Home Assistant app](app/DOCS.md). All three run the same CPU inference code.

**How the original 3.0 voice works.** The pretrained model takes one 5.35-second recording as a prompt. Double adds short modulated reflections and harmonics to the generated speech. No training was needed for that voice. You can use your own recording, turn Double off, or [fit a small speaker projection](docs/TRAINING.md) as a separate experiment.

## Install in Home Assistant

Open the badge above or add `https://github.com/karosc/threepio-vox` under **Settings → Apps → Install app → ⋮ → Repositories**. Install **Threepio Vox**, then [choose the prompt and configure the app](app/DOCS.md) before starting. The app builds locally from this repository on amd64. It does not need a separate CLI install.

For the original **Threepio 3.0** voice, enable **Use the published sample** if permitted, select **Double** and leave **Load adapter.safetensors** off. A +3 dB gain is a useful starting point when matching Piper. No extra clips or training are needed. The public WAV stays outside Git and is cached after its first verified download.

For a Home Assistant OS VM running this app, start with **6 vCPUs and 8 GiB RAM**. For a shared VM also running local speech recognition and music services, allow **8 vCPUs and 12 GiB** if available. If the voice stays on another computer, connect through Wyoming and leave these resources on that computer. See [sizing and deployment](app/DOCS.md#size-the-vm) for details.

## First WAV

Use x86-64 Windows or Linux, Python 3.11 and [uv](https://docs.astral.sh/uv/). Run commands from the repository root. The app directory is both the Python project and the Home Assistant build context. The lock targets CPU builds for those two platforms. No GPU is required. ARM builds are outside the current lock.

Allow several GB for packages and about 1.1 GB for inference assets. Training adds 946 MB of weights. For a first trial use a machine with ample free memory, particularly for training. The Linux container is a convenient way to get the native libraries on Linux. See the [Dockerfile](app/Dockerfile) for the Debian packages.

```sh
uv sync --project app --frozen --python 3.11
uv run --project app --frozen threepio setup
```

Copy a recording you're authorized to use to `private/reference.wav`. Choose a clear, single-speaker English WAV between 1 and 20 seconds long, with no music or overlapping voices. Alternatively, to reproduce the original 3.0 prompt when permitted, run `uv run --project app --frozen threepio setup --published`. This opts into downloading [Xerror's published reference](https://huggingface.co/Xerror/XTTS-v2_C3PO/blob/7eaae949ec00eb138ae9ba62e7e337acfe172072/voice_C3PO/c3po_noisy.wav). Use an empty reference location for that option.

```sh
uv run --project app --frozen threepio say "Right away, sir." --output private/hello.wav --seed 42
uv run --project app --frozen threepio say "Right away, sir." --output private/dry.wav --seed 42 --effect dry
```

Each invocation loads the model. Use a new output name for each render. Omit the text argument to read UTF-8 from stdin. Use `--reference path/to/voice.wav` to override the prompt. A fixed seed helps with comparisons on the same machine. Expect some variation across platforms.

## Adjust speaking speed

Set **Speaking speed** in the Home Assistant app, or pass `--speed` to `say` or `serve`. Try `0.90` for speech about 10% slower. The range is 0.80 to 1.20. The default of 1.00 bypasses tempo processing. At other speeds the engine uses the FFmpeg `atempo` filter through PyAV to adjust duration while preserving pitch. It processes speech as chunks arrive, before Double and gain. No separate FFmpeg executable is needed.

```sh
uv run --project app --frozen threepio say "Right away, sir." --seed 42 --speed 0.90 -o private/slower.wav
uv run --project app --frozen threepio serve --port 10201 --speed 0.90 --gain-db 3
```

## Match the speech volume

Add `--gain-db 3` to `say` or `serve` for a +3 dB boost without changing music volume. Both dry and Double support -18 to +12 dB. Zero preserves the original PCM. Positive gain softens peaks to limit clipping. The same setting in the Home Assistant app is `gain_db`. Restart the server or app after changing it.

```sh
uv run --project app --frozen threepio say "Right away, sir." --seed 42 --gain-db 3 -o private/louder.wav
uv run --project app --frozen threepio serve --port 10201 --gain-db 3
```

## Serve over Wyoming

```sh
uv run --project app --frozen threepio serve --port 10201
```

Wait for `Ready`, then use a second terminal from the same directory.

```sh
uv run --project app --frozen python app/tests/probe.py --port 10201 --output private/check.wav
```

The probe discovers the voice, waits for audio **before sending the end of the text**, reconstructs a WAV, cancels a request and makes another. Stop the server with Ctrl+C. The example uses 10201 so another service can keep 10200.

- Defaults are `127.0.0.1:10200`, `--name threepio-3.0`, `--effect double`, `--gguf-threads 5` and `--torch-threads 4`. Choose a distinct name for a second instance.
- For a separate Home Assistant machine, allow only its IP through the host firewall, set `--host` to the server's private interface address, then add **Wyoming Protocol** in Devices & services with that address and port. Wyoming here has no authentication or TLS. Keep it on a trusted network and never forward it to the internet.
- The server caches the model and prompt, serializes inference on one worker and sends 24 kHz mono signed 16-bit little-endian PCM. It accepts complete requests or incremental text. It buffers text to a phrase boundary, splits long replies and caps input at 3,000 characters per request. A short reply may wait for the end of input.
- For Home Assistant OS, see the [app installation guide](app/DOCS.md). Choose one host for each endpoint.

## Offline use and reproducibility

`setup` fetches only missing files. It verifies [SHA-256 hashes](app/src/threepio_vox/checksums.json) and refuses to replace a mismatched file. Move a damaged file aside before retrying. Use `setup --offline` to check a cache, `setup --offline --source /path/to/cache` to copy one, and `setup --training` to include the full model. Copy your own reference separately. Use `threepio --home /path/to/cache say ...` or set `VOX_HOME` to change the default `./private` directory.

The model runs locally after setup. To avoid any Python package resolution on an offline machine, use the installed `app/.venv/Scripts/threepio.exe` on Windows or `app/.venv/bin/threepio` on Linux. Use uv for installation. [pyproject.toml](app/pyproject.toml) explicitly lists the English runtime dependencies instead of importing all optional upstream demo dependencies. [uv.lock](app/uv.lock) pins the packages, including the platform-specific llama.cpp wheels.

### Standalone Docker

After preparing `private/` above, run these commands from the repository root in PowerShell or a POSIX shell. For deployment, mount a dedicated directory containing only the required assets and prompt.

```sh
docker build -t threepio-vox:local app
docker run --rm -p 127.0.0.1:10201:10200 --mount "type=bind,source=$PWD/private,target=/data/vox,readonly" threepio-vox:local serve --host 0.0.0.0
```

Docker uses the Home Assistant entry point by default. The explicit `serve` command above runs standalone. The image contains the runtime and code. The model and reference live outside it.

## Development and rights

Run `uv run --project app --frozen python -m unittest discover -s app/tests` for the model-free checks. See [verification](docs/VERIFICATION.md) for real-model tests and their limits. Training and inference share the reference validation, codec and speaker encoder. The [server](app/src/threepio_vox/server.py) and CLI share the [engine](app/src/threepio_vox/engine.py), [phrase handling](app/src/threepio_vox/speech.py) and [Double preset](app/src/threepio_vox/effects.py).

This repository ships source and asset checksums. Keep recordings, trained adapters, caches, generated speech and credentials private. The [VoXtream3 model card](https://huggingface.co/herimor/voxtream3) specifies CC BY-NC 4.0. Review the applicable terms for [VoXtream](https://github.com/herimor/voxtream), [Mimi](https://huggingface.co/kyutai/moshiko-pytorch-bf16), [ReDimNet2](https://github.com/PalabraAI/redimnet2), [llama-cpp-python](https://github.com/abetlen/llama-cpp-python) and any reference recordings before use or distribution. A public download does not confer rights to a voice.
