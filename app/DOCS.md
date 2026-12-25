# Threepio Vox for Home Assistant

This is a Supervisor app (formerly called an add-on) for **amd64 Home Assistant OS**. It runs its own CPU model and advertises one English voice to the built-in Wyoming Protocol integration. It requires no custom integration in `custom_components`. If you already run the server elsewhere, you can connect to that server directly.

## Size the VM

The [Home Assistant OS VM requirements](https://contributors.home-assistant.io/os/operating-system/virtual-machine/) start at 2 vCPUs and 2 GB RAM. The following are planning recommendations for x86-64 machines. Leave enough capacity on the hypervisor for other guests.

| Where speech runs | Suggested Home Assistant VM | Notes |
| --- | --- | --- |
| External Windows or Linux Wyoming server | 2 vCPUs, 4 GiB for a light HA workload | Keep the existing allocation if HA already runs well. No local TTS model is loaded. |
| Threepio Vox in Home Assistant OS | 6 vCPUs, 8 GiB (8192 MiB) | Start here for the app and light automations. |
| App plus local speech recognition, music and other services | 8 vCPUs, 12 GiB (12288 MiB) | Allow headroom for overlapping work if available. |

In a Linux container with the default thread counts, four logical CPUs struggled to keep up. With six, time to first audio was 3.96 seconds on the first request after warmup, then 0.54 and 0.44 seconds. Peak container memory stayed below 3.4 GiB across those runs. These measurements exclude Home Assistant and other apps. See [test conditions and limitations](https://github.com/karosc/threepio-vox/blob/main/docs/VERIFICATION.md).

These are starting points. The per-engine thread settings do not reserve CPU cores. Check actual CPU load and available RAM during startup and several long replies while other services are active. Frequent pauses under high CPU load call for more CPU time or moving speech to an external server. Train adapters on another computer.

## Install from GitHub

1. [Add this app repository](https://my.home-assistant.io/redirect/supervisor_add_addon_repository/?repository_url=https%3A%2F%2Fgithub.com%2Fkarosc%2Fthreepio-vox) or open **Settings → Apps → Install app → ⋮ → Repositories**. Enter `https://github.com/karosc/threepio-vox` and select **Add**. Use the repository root. See [Home Assistant's repository guide](https://developers.home-assistant.io/docs/apps/repository/).
2. Refresh the store, find **Threepio Vox** under that repository and select **Install**. Supervisor builds the image locally. Allow several minutes, several GB of free space and internet access for the build and first download.
3. Choose a reference before starting. The following example uses the published 3.0 prompt. Only enable that option if permitted. For your own WAV, leave `published_reference` off and follow **Choose a prompt** below.

```yaml
voice_name: threepio-local
published_reference: true
use_adapter: false
effect: double
gain_db: 3
speed: 0.90
gguf_threads: 5
torch_threads: 4
download_models: true
```

4. Save the options. Follow **Start and connect** below. For future releases, use **Check for updates** in the app store. Keep the same repository URL to preserve the app identity.

## Alternative local install

1. Open the [local apps folder](https://contributors.home-assistant.io/apps/first-app/) through Samba or Terminal & SSH. Extract the app-only archive into `local_apps`. The result should be `local_apps/threepio_vox/config.yaml` alongside `Dockerfile`, `pyproject.toml`, `uv.lock` and `src/`. If using a clean checkout, copy the contents of `app/` into `local_apps/threepio_vox/`. Exclude virtual environments, caches and recordings.
2. In **Settings → Apps → Install app**, open the menu, select **Check for updates**, then install **Threepio Vox** from Local apps. Building the image requires internet access and several GB of free disk. Check Supervisor logs if it does not appear.

## Start and connect

1. Choose the prompt and configuration below. Leave the external network port disabled for Home Assistant on the same Supervisor. If another endpoint already advertises `threepio-3.0`, set a distinct `voice_name` such as `threepio-local` for this trial.
2. Start the app. Wait for `Ready` in its log. The first run downloads the pinned models and warms the voice. A cold start can take minutes. Subsequent starts verify the stored assets.
3. Go to **Settings → Devices & services** and configure the discovered **Wyoming Protocol** endpoint. If discovery fails, manually add Wyoming Protocol using the internal hostname shown on the app's Info page and port `10200`. Do not use `localhost` to connect from another container.

## Choose a prompt

**Your own voice.** Put `reference.wav` in this app's [public configuration folder](https://contributors.home-assistant.io/apps/reference/configuration/), normally `app_configs/650cacaf_threepio_vox/` for the exact repository URL above or `app_configs/local_threepio_vox/` for a local install. The app sees this directory read-only at `/config`. This folder is separate from the main Home Assistant configuration. Choose a mono or stereo WAV, 1–20 seconds long, with one clear English speaker. Protect access to the share and backups. Use only recordings you have permission to process.

**Original 3.0 preset.** If authorized to use [Xerror's c3po_noisy.wav](https://huggingface.co/Xerror/XTTS-v2_C3PO/blob/7eaae949ec00eb138ae9ba62e7e337acfe172072/voice_C3PO/c3po_noisy.wav), enable **Use the published sample** and leave `effect` at `double`. This uses one 5.35-second prompt. Leave `use_adapter` off to reproduce the preset. The app fetches the pinned revision and verifies the WAV once downloaded and at each subsequent startup. If the upstream file becomes unavailable and you have a permitted backup, put it in the app configuration folder as `reference.wav` and turn off `published_reference`. The [VoXtream3 model card](https://huggingface.co/herimor/voxtream3) specifies CC BY-NC 4.0.

## Configuration

| Option | Default | What it controls |
| --- | --- | --- |
| `voice_name` | `threepio-3.0` | Name exposed over Wyoming |
| `published_reference` | false | Download and use the published prompt instead of the mounted recording |
| `use_adapter` | false | Load `adapter.safetensors` from the app configuration folder |
| `effect` | `double` | Use `dry` for unprocessed speech |
| `gain_db` | 0 | Speech level in whole dB from -18 to +12. Start at +3 if quieter than Piper |
| `speed` | 1.0 | Speaking speed from 0.80 to 1.20. Try 0.90 for a more deliberate delivery |
| `gguf_threads` | 5 | CPU threads for GGUF operations, 1–32 |
| `torch_threads` | 4 | CPU threads for PyTorch, 1–32 |
| `download_models` | true | Fetch missing assets. Disable after a successful start for cache-only operation |

Save and restart after changing the configuration or replacing files.

**Speaking speed** works with both Double and dry speech. Version 0.3.0 adds this option and preserves the original pace on upgrade. The example above slows delivery by about 10%. Try 0.95 for a smaller change, 1.00 to bypass the filter or 1.10 for faster speech. The streaming tempo filter preserves pitch and can add a small amount of buffering. Test with a fresh phrase to avoid cached speech. You can change the speed without retraining or reconfiguring the Assist pipeline.

For a volume comparison, leave the speaker volume fixed, set **Speech gain (dB)** to 3, and try a fresh phrase. Adjust by 1 dB at a time. Boosts soften loud peaks automatically. Large boosts can make the voice sound compressed. Setting 0 restores the original level.

For adapters, train with the project CLI on another computer and supply the exact WAV used for training. Only use trusted adapters. To undo an adapter experiment, set `use_adapter` to false and restart.

## Test and recover

Record your previous assistant and voice settings. Test a fresh sentence with **Try voice** before changing the Assist pipeline. Then try a short confirmation and a longer reply on the satellite. Listen for pauses, missing words and volume differences at a fixed speaker level. Check that interrupted music resumes. The logged first chunk measures server delivery. Measure the time to audible speech at the actual speaker separately.

The model cache lives under `/data/vox`. After a restore, re-enable downloads if the cache is missing. An invalid checksum, missing prompt or mismatched adapter stops startup. Check the app log and restore the expected files. The Wyoming listener has no authentication. Keep it internal unless a trusted client specifically needs an external port.

For rollback, reselect the previous voice in Home Assistant and stop this app. Disable its start-on-boot setting if you plan to leave it stopped. Keep the previous TTS service installed.
