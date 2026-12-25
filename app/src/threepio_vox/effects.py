"""Causal Double preset, with continuous phase and short modulated reflections."""

import numpy as np
from scipy.signal import butter, sosfilt

RATE = 24000
# Base delay (ms), modulation depth (ms), oscillator frequency (Hz), gain
TAPS = ((9.4, 0.88, 0.69, 0.35), (15.6, 0.69, 1.13, 0.22), (3.77, 0.10, 0.43, 0.105))
CARRIERS = ((32, 0.115),)


def tempo(frames, speed):
    """Pitch-preserving tempo change with one continuous filter per phrase."""
    if speed == 1.0:
        yield from frames
        return

    import av

    graph = av.filter.Graph()
    source = graph.add_abuffer(sample_rate=RATE, format="flt", layout="mono")
    adjust = graph.add("atempo", str(speed))
    sink = graph.add("abuffersink")
    source.link_to(adjust)
    adjust.link_to(sink)
    graph.configure()

    def drain():
        while True:
            try:
                frame = graph.pull()
            except (av.error.BlockingIOError, av.error.EOFError):
                break
            yield frame.to_ndarray().reshape(-1)

    # Feeding a whole model chunk at once can add another 80 ms of lookahead.
    # Feed 10 ms at a time and coalesce available output for Wyoming.
    block = RATE // 100
    pts = 0
    for samples in frames:
        output = []
        for start in range(0, len(samples), block):
            x = np.ascontiguousarray(samples[start : start + block], dtype=np.float32)
            frame = av.AudioFrame.from_ndarray(x[None, :], format="flt", layout="mono")
            frame.sample_rate = RATE
            frame.pts = pts
            pts += len(x)
            graph.push(frame)
            output.extend(drain())
        if output:
            yield np.concatenate(output)
    if pts:
        graph.push(None)
        yield from drain()


def limit_peaks(result):
    """Soft knee above 86% of full scale, with 1% headroom. Modifies its input."""
    mag = np.abs(result)
    clipped = mag > 0.86
    result[clipped] = np.sign(result[clipped]) * (
        0.86 + 0.13 * np.tanh((mag[clipped] - 0.86) / 0.13)
    )
    return result


def output_gain(samples, db):
    """Fixed level across the utterance, without buffering or chunk normalization."""
    if not -18 <= db <= 12:
        raise ValueError("Gain must be between -18 and +12 dB")
    if db == 0:
        return samples
    scaled = samples * (10.0 ** (db / 20.0))
    return limit_peaks(scaled) if db > 0 else scaled


def peak(f, q, db):
    w = 2 * np.pi * f / RATE
    a = 10 ** (db / 40)
    alpha = np.sin(w) / (2 * q)
    return np.array(
        [
            1 + alpha * a,
            -2 * np.cos(w),
            1 - alpha * a,
            1 + alpha / a,
            -2 * np.cos(w),
            1 - alpha / a,
        ]
    ) / (1 + alpha / a)


class Filter:
    def __init__(self, sos):
        self.sos = np.array(sos, dtype=np.float64)
        self.z = np.zeros((len(self.sos), 2))

    def __call__(self, x):
        y, self.z = sosfilt(self.sos, x, zi=self.z)
        return y


class Double:
    """Causal, one output per input. No added sound on silent input or look-ahead."""

    def __init__(self):

        self.n = 0
        self.history = np.zeros(round(0.024 * RATE))
        # Keep the direct signal clear while shaping the metallic harmonics.
        self.tone = Filter(
            [
                *butter(2, 92, btype="highpass", fs=RATE, output="sos"),
                peak(808, 3, 2.8 * 0.91),
                peak(2450, 1.6, -2.35 * 0.91),
                peak(5750, 1.1, 3.4 * 0.91),
            ]
        )
        self.effect_band = Filter(
            butter(2, [330, 3900], btype="bandpass", fs=RATE, output="sos")
        )
        self.shaped = Filter(
            butter(2, [540, 6350], btype="bandpass", fs=RATE, output="sos")
        )

    def process(self, samples):
        x = np.asarray(samples, dtype=np.float64)
        if x.ndim != 1 or not np.isfinite(x).all():
            raise ValueError("Expected finite mono samples")
        if not x.size:
            return x.astype(np.float32)

        y = self.tone(x)
        # Restrict distortion and the metallic reflections mainly to voiced mids.
        # The unmodulated direct signal carries transients and sibilants.
        mids = self.effect_band(y)
        u = 2.9 * mids
        harmonics = self.shaped(
            (np.tanh(u + 0.14) - np.tanh(0.14) - u * (1 - np.tanh(0.14) ** 2)) / 2.9
        )
        colour = mids + 0.70 * harmonics
        buf = np.concatenate((self.history, colour))
        n = np.arange(len(x))
        phase = (self.n + n) * (2 * np.pi / RATE)
        wet = np.zeros_like(y)
        for i, (ms, depth, hz, gain) in enumerate(TAPS):
            offset = (ms + depth * np.sin(hz * phase + 2.4 * i)) * (RATE / 1000)
            delay = np.ceil(offset).astype(np.int64)
            k = n + len(self.history) - delay
            wet += gain * (buf[k] + (delay - offset) * (buf[k + 1] - buf[k]))
        self.history = buf[-len(self.history) :].copy()
        for hz, depth in CARRIERS:
            wet += depth * colour * np.sin(phase * hz)
        self.n += len(x)
        result = y + 0.86 * harmonics + wet
        return limit_peaks(result).astype(np.float32)
