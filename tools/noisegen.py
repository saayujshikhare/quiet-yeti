"""Synthetic noise bank: room tone, hiss, hum, fan, keys, knocks, babble."""

import numpy as np


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2) + 1e-20))


def scale_dbfs(x: np.ndarray, dbfs: float) -> np.ndarray:
    target = 10.0 ** (dbfs / 20.0)
    return (x * (target / max(rms(x), 1e-12))).astype(np.float32)


def white(n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.standard_normal(n).astype(np.float32)


def _shaped(n: int, rng: np.random.Generator, exponent: float) -> np.ndarray:
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(spec.size, dtype=np.float64)
    f[0] = 1.0
    spec /= f ** exponent
    y = np.fft.irfft(spec, n)
    return (y / max(np.max(np.abs(y)), 1e-9)).astype(np.float32)


def pink(n: int, rng: np.random.Generator) -> np.ndarray:
    return _shaped(n, rng, 0.5)


def brown(n: int, rng: np.random.Generator) -> np.ndarray:
    return _shaped(n, rng, 1.0)


def _bandpass(x: np.ndarray, fs: int, lo: float, hi: float) -> np.ndarray:
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(x.size, 1.0 / fs)
    spec[(f < lo) | (f > hi)] = 0.0
    return np.fft.irfft(spec, x.size).astype(np.float32)


def hiss(n: int, fs: int, rng: np.random.Generator, dbfs: float = -55.0) -> np.ndarray:
    return scale_dbfs(_bandpass(white(n, rng), fs, 2500.0, min(20000.0, fs / 2 - 100)),
                      dbfs)


def hum(n: int, fs: int, rng: np.random.Generator, base: float = 60.0,
        dbfs: float = -57.0) -> np.ndarray:
    t = np.arange(n) / fs
    phase = rng.uniform(0, 2 * np.pi, 6)
    y = np.zeros(n, dtype=np.float64)
    for k in range(1, 7):
        if base * k > fs * 0.45:
            break
        y += (0.9 / k) * np.sin(2 * np.pi * base * k * t + phase[k - 1])
    return scale_dbfs(y.astype(np.float32), dbfs)


def fan(n: int, fs: int, rng: np.random.Generator, dbfs: float = -50.0) -> np.ndarray:
    t = np.arange(n) / fs
    body = _bandpass(brown(n, rng), fs, 40.0, 1200.0)
    whine = 0.25 * np.sin(2 * np.pi * 118.0 * t + rng.uniform(0, 6.28))
    y = body + whine.astype(np.float32)
    return scale_dbfs(y, dbfs)


def clicks(n: int, fs: int, rng: np.random.Generator, count: int = 5,
           dbfs: float = -20.0) -> np.ndarray:
    y = np.zeros(n, dtype=np.float32)
    for _ in range(count):
        start = int(rng.integers(0, max(1, n - int(0.02 * fs))))
        length = int(rng.integers(int(0.002 * fs), int(0.012 * fs)))
        burst = rng.standard_normal(length) * np.exp(
            -np.linspace(0, 8, length)).astype(np.float32)
        y[start:start + length] += burst
    return scale_dbfs(y, dbfs) if rms(y) > 0 else y


def thumps(n: int, fs: int, rng: np.random.Generator, count: int = 2,
           dbfs: float = -24.0) -> np.ndarray:
    y = np.zeros(n, dtype=np.float32)
    for _ in range(count):
        start = int(rng.integers(0, max(1, n - int(0.15 * fs))))
        length = int(0.14 * fs)
        t = np.arange(length) / fs
        f = rng.uniform(60.0, 120.0)
        burst = np.sin(2 * np.pi * f * t) * np.exp(-t * 28.0)
        y[start:start + length] += burst.astype(np.float32)
    return scale_dbfs(y, dbfs) if rms(y) > 0 else y


def room_tone(n: int, fs: int, rng: np.random.Generator, dbfs: float = -52.0) -> np.ndarray:
    tone = _bandpass(pink(n, rng), fs, 50.0, 4000.0)
    mod = 1.0 + 0.15 * np.sin(2 * np.pi * 0.13 * np.arange(n) / fs)
    return scale_dbfs(tone * mod.astype(np.float32), dbfs)


def mix_at_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    c = rms(clean)
    n = rms(noise)
    if n < 1e-12 or c < 1e-12:
        return (clean + noise).astype(np.float32)
    gain = c / (n * 10.0 ** (snr_db / 20.0))
    return (clean + noise * gain).astype(np.float32)


def random_noise(n: int, fs: int, rng: np.random.Generator) -> np.ndarray:
    """One noise scene with a randomised composition."""
    y = np.zeros(n, dtype=np.float32)
    kind = rng.integers(0, 6)
    level = rng.uniform(-62.0, -40.0)
    if kind == 0:
        y = hiss(n, fs, rng, level)
    elif kind == 1:
        y = room_tone(n, fs, rng, level)
    elif kind == 2:
        y = fan(n, fs, rng, level)
    elif kind == 3:
        y = scale_dbfs(pink(n, rng), level)
    elif kind == 4:
        y = hum(n, fs, rng, 60.0 if rng.random() < 0.5 else 50.0, level)
        y += hiss(n, fs, rng, level - 4.0)
    else:
        y = hiss(n, fs, rng, level - 2.0) + room_tone(n, fs, rng, level - 2.0)
    if rng.random() < 0.45:
        y += clicks(n, fs, rng, int(rng.integers(1, 5)),
                    rng.uniform(-30.0, -16.0))
    if rng.random() < 0.30:
        y += thumps(n, fs, rng, int(rng.integers(1, 3)),
                    rng.uniform(-34.0, -22.0))
    return y.astype(np.float32)
