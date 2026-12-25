# Verification notes

## Release 0.3.0

All 17 tests passed on Windows and in a Linux Docker build with networking disabled for the tests. This includes an app configuration test that checks the duration of the actual PCM output with a synthetic model input and verifies a cancelled phrase cannot affect the next phrase.

The Windows test used the published prompt, Double, seed 55661 and the comparison line below. At 1.00 the audio frames matched the baseline SHA-256 exactly. At 0.90 the duration increased from 2.72 seconds to 3.02 seconds. At 1.10 it decreased to 2.47 seconds. The automated streaming test uses a 220 Hz tone to check pitch and duration, including the final buffered samples.

With the app options set to `speed: 0.90`, the Windows Wyoming test delivered the first chunk before the end of input, reconstructed a WAV, cancelled a request and completed the next one. During a simultaneous Docker build the first chunk arrived at 0.797 seconds and the estimated extra buffer was 0.890 seconds. This measures the loaded development VM. Audible timing and the settings screen on Home Assistant OS still need a hardware test.

## Release 0.2.0

An anonymous clone of the GitHub repository built in Docker. The image passed all 14 tests offline. The app then ran with the reference option enabled, Double, +3 dB, five GGUF threads and four PyTorch threads. A verified cache with the published sample was copied into Linux storage. Networking was disabled. The host used Docker Desktop inside a 12-vCPU Windows VM on a Ryzen 9 9950X. Docker CPU affinity restricted the number of available logical CPUs. Memory was capped at 4 GiB with no extra swap.

| Available CPUs | First audio | Last chunk | Audio duration | Estimated extra buffer |
| --- | ---: | ---: | ---: | ---: |
| 4 | 3.942 s | 38.809 s | 2.40 s | 32.546 s |
| 6, first trial after restart | 3.960 s | 7.018 s | 3.04 s | 0.156 s |
| 6, second trial | 0.544 s | 3.175 s | 2.72 s | 0.122 s |
| 6, third trial | 0.442 s | 2.468 s | 2.16 s | 0.196 s |
| 8, warm | 0.462 s | 2.826 s | 2.64 s | 0.076 s |
| 8, warm | 0.426 s | 2.781 s | 2.64 s | 0.113 s |

For the final two trials, CPU affinity was widened from six to eight on the same warm process. Both probes passed. Startup on eight CPUs was not measured.

The four-CPU run was stopped after the first completed synthesis to change the allocation. An earlier Windows bind-mount trial on four CPUs was also slow, with 8.71 seconds to first audio. Both storage and host load can affect results. All three six-CPU probes passed cancellation and recovery. The highest observed Linux cgroup memory peak for the two local-storage configurations was 3.33 GiB including cache. No memory limit event occurred in the six-CPU test. These short runs on a nested VM do not isolate the cause of the slowdowns. The [VM recommendations](../app/DOCS.md#size-the-vm) include additional room for Home Assistant. Simultaneous recognition and music workloads were not tested.

All 14 automated tests passed. They include neutral, boosted and reduced gain, streaming boundaries, peak protection, both voice effects, and agreement between the app configuration, translations, package and Wyoming discovery version. A seeded +3 dB CLI render measured 3.00 dB higher RMS than the unmodified comparison file. No samples reached full scale. This test measures speech level only. Match Piper by ear at the same playback volume.

## Initial 0.1.0 baseline

These are local smoke tests on an x86-64 Windows VM and a Linux amd64 container on Docker Desktop. They describe the development environment. Measure your own latency and playback before switching an assistant.

## Reproduce the checks

From the root of a clean checkout, follow the [setup instructions](../README.md) with Python 3.11 and uv. Development used uv 0.13.13, VoXtream 0.3.0, CPU PyTorch and torchaudio 2.8.0, llama-cpp-python 0.3.38 and Wyoming 1.12.0. See the [lockfile](../app/uv.lock) for the complete environment.

```sh
uv lock --project app --check
uv run --project app --frozen python -m unittest discover -s app/tests
uv run --project app --frozen threepio setup --offline
uv run --project app --frozen threepio serve --port 10201
```

In a second terminal, run `uv run --project app --frozen python app/tests/probe.py --port 10201 --output private/probe.wav`. Choose a new file for each run. The automated tests cover the CPU effect, input handling, interleaved clients, asset and adapter checks, WAV output, app configuration and a mocked Supervisor announcement.

## Voice and adaptation

The original service worker and this project's base engine produced identical PCM in the Windows test environment for one line with the published prompt, Double and seed 55661.

```sh
uv run --project app --frozen threepio say "Oh dear, there seems to be a leak by the stairs." --seed 55661 -o private/comparison.wav
```

The 2.72-second output had PCM SHA-256 `6c7bd10aa29ca856c5df47f1e75e4945424fd5915ff7f90edeadb284d5fd862c`. Hash the WAV's audio frames only. Different platforms or versions can yield different samples.

The [experimental trainer](TRAINING.md) ran on three private training clips and three held-out clips, separate from the reference. Mean validation loss was 4.02959 initially, 4.02214 after one epoch and 4.01424 after two. A separate CLI run reproduced the first epoch. The saved adapter loaded into the quantized runtime and produced a different WAV. The pilot verifies the code path. Its size and loss metric cannot establish an improvement in voice quality. The original preset uses no adapter.

## Wyoming streaming

Each warm test waited for the first audio chunk after the first sentence before sending the second sentence. Discovery, incremental audio, WAV reconstruction, cancellation and a subsequent full-text request succeeded on both platforms.

| Environment | First chunk | Server total | Audio duration | Estimated extra buffer |
| --- | ---: | ---: | ---: | ---: |
| Windows while Linux was starting | 0.531 s | 3.281 s | 2.32 s | Unmeasured |
| Windows with test container stopped | 0.375 s | 1.813 s | 2.48 s | 0.000 s |
| Linux app, offline run 1 | 0.456 s | 2.581 s | 2.56 s | Unmeasured |
| Linux app, offline run 2 | 0.409 s | 2.442 s | 2.32 s | Unmeasured |
| Linux app, offline run 3 | 0.501 s | 2.837 s | 2.56 s | 0.106 s |

The probe computes the maximum elapsed time since the first chunk minus audio already received before each arrival, floored at zero. This estimates how much buffering would avoid starvation in that trace. The client measures only network delivery and includes a deliberate pause in text input. It cannot measure audible latency, Home Assistant buffering or satellite behavior.

The Docker test ran the app's `ha` command with staged assets, `download_models` disabled, a mounted reference, test options and Docker networking set to `none`. The Wyoming client used loopback inside the container. The Supervisor API was simulated in unit tests. Installation, automatic discovery and playback on physical Home Assistant hardware remain unverified. Follow the [app checklist](../app/DOCS.md) before switching.
