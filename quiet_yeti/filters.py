"""Small, fast time-domain DSP blocks.

Everything is mono float32 at 48 kHz and keeps its own state so it can run
block by block inside an audio callback.
"""

import math

import numpy as np
from scipy.signal import lfilter

TWO_PI = 2.0 * math.pi
EPS = 1e-12


def db_to_lin(db: float) -> float:
    return 10.0 ** (db / 20.0)


class Biquad:
    """Second order IIR filter with a direct form II transposed state."""

    def __init__(self, b, a, dtype=np.float32):
        # float64 coefficients: scipy's lfilter is fastest on its native path
        self.b = np.asarray(b, dtype=np.float64)
        self.a = np.asarray(a, dtype=np.float64)
        self.zi = np.zeros(2, dtype=dtype)

    def process(self, x: np.ndarray) -> np.ndarray:
        y, self.zi = lfilter(self.b, self.a, x, zi=self.zi)
        return y

    def reset(self):
        self.zi.fill(0.0)

    # --- designs -------------------------------------------------------
    @staticmethod
    def highpass(fs: float, f0: float, q: float = 0.7071) -> "Biquad":
        w0 = TWO_PI * f0 / fs
        alpha = math.sin(w0) / (2.0 * q)
        cw = math.cos(w0)
        b0 = (1.0 + cw) / 2.0
        b1 = -(1.0 + cw)
        b2 = (1.0 + cw) / 2.0
        a0 = 1.0 + alpha
        return Biquad([b0 / a0, b1 / a0, b2 / a0],
                      [1.0, -2.0 * cw / a0, (1.0 - alpha) / a0])

    @staticmethod
    def low_shelf(fs: float, f0: float, gain_db: float, q: float = 0.7071) -> "Biquad":
        A = 10.0 ** (gain_db / 40.0)
        w0 = TWO_PI * f0 / fs
        alpha = math.sin(w0) / (2.0 * q)
        cw = math.cos(w0)
        s = 2.0 * math.sqrt(A) * alpha
        b0 = A * ((A + 1.0) - (A - 1.0) * cw + s)
        b1 = 2.0 * A * ((A - 1.0) - (A + 1.0) * cw)
        b2 = A * ((A + 1.0) - (A - 1.0) * cw - s)
        a0 = (A + 1.0) + (A - 1.0) * cw + s
        a1 = -2.0 * ((A - 1.0) + (A + 1.0) * cw)
        a2 = (A + 1.0) + (A - 1.0) * cw - s
        return Biquad([b0 / a0, b1 / a0, b2 / a0], [1.0, a1 / a0, a2 / a0])

    @staticmethod
    def high_shelf(fs: float, f0: float, gain_db: float, q: float = 0.7071) -> "Biquad":
        A = 10.0 ** (gain_db / 40.0)
        w0 = TWO_PI * f0 / fs
        alpha = math.sin(w0) / (2.0 * q)
        cw = math.cos(w0)
        s = 2.0 * math.sqrt(A) * alpha
        b0 = A * ((A + 1.0) + (A - 1.0) * cw + s)
        b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cw)
        b2 = A * ((A + 1.0) + (A - 1.0) * cw - s)
        a0 = (A + 1.0) - (A - 1.0) * cw + s
        a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cw)
        a2 = (A + 1.0) - (A - 1.0) * cw - s
        return Biquad([b0 / a0, b1 / a0, b2 / a0], [1.0, a1 / a0, a2 / a0])

    @staticmethod
    def lowpass(fs: float, f0: float, q: float = 0.7071) -> "Biquad":
        w0 = TWO_PI * f0 / fs
        alpha = math.sin(w0) / (2.0 * q)
        cw = math.cos(w0)
        b0 = (1.0 - cw) / 2.0
        b1 = 1.0 - cw
        b2 = (1.0 - cw) / 2.0
        a0 = 1.0 + alpha
        return Biquad([b0 / a0, b1 / a0, b2 / a0],
                      [1.0, -2.0 * cw / a0, (1.0 - alpha) / a0])

    @staticmethod
    def notch(fs: float, f0: float, q: float = 30.0) -> "Biquad":
        w0 = TWO_PI * f0 / fs
        alpha = math.sin(w0) / (2.0 * q)
        cw = math.cos(w0)
        a0 = 1.0 + alpha
        return Biquad([1.0 / a0, -2.0 * cw / a0, 1.0 / a0],
                      [1.0, -2.0 * cw / a0, (1.0 - alpha) / a0])


class FilterChain:
    """Series of biquads; each keeps its own state for block streaming."""

    def __init__(self, filters=None):
        self.filters = list(filters or [])

    def process(self, x: np.ndarray) -> np.ndarray:
        y = x
        for f in self.filters:
            y = f.process(y)
        return y

    def reset(self):
        for f in self.filters:
            f.reset()


def hum_chain(fs: float, base_hz: float, depth_db: float = -24.0,
              harmonics: int = 6, f_min: float = 0.0) -> FilterChain:
    """Narrow notches on mains hum and its harmonics.

    Notches below f_min are skipped: the rumble high-pass already removes them.
    """
    if base_hz <= 0:
        return FilterChain([])
    q = max(12.0, 24.0 + abs(depth_db))  # deep notches stay narrow
    filters = []
    for h in range(1, harmonics + 1):
        f0 = base_hz * h
        if f0 > fs * 0.45:
            break
        if f0 < f_min:
            continue
        filters.append(Biquad.notch(fs, f0, q=q))
    return FilterChain(filters)


def dc_block(x: np.ndarray, state: np.ndarray, pole: float = 0.995) -> np.ndarray:
    """One pole DC blocker; state is a one element filter delay."""
    y, zf = lfilter([1.0, -1.0], [1.0, -pole], x, zi=state)
    state[:] = zf
    return y


class SoftLimiter:
    """Peak limiter with smooth gain and a tanh safety clip."""

    def __init__(self, fs: float, ceiling_db: float = -1.0,
                 attack_ms: float = 2.0, release_ms: float = 120.0):
        self.ceiling = db_to_lin(ceiling_db)
        self.attack = math.exp(-1.0 / (fs * attack_ms / 1000.0))
        self.release = math.exp(-1.0 / (fs * release_ms / 1000.0))
        self.gain = 1.0
        self.peak = 0.0

    def process(self, x: np.ndarray) -> np.ndarray:
        absx = np.abs(x)
        peak = float(absx.max()) if x.size else 0.0
        self.peak = max(peak, self.peak * 0.999)
        if peak > self.ceiling:
            target = self.ceiling / peak
        else:
            target = 1.0
        if target < self.gain:
            self.gain = self.attack * self.gain + (1.0 - self.attack) * target
        else:
            self.gain = self.release * self.gain + (1.0 - self.release) * target
        y = x * self.gain
        # gentle safety clip only when needed (most frames never touch it)
        knee = self.ceiling * 0.98
        if float(np.abs(y).max()) > knee:
            y = np.where(np.abs(y) > knee, np.tanh(y / knee) * knee, y)
        return y.astype(np.float32, copy=False)


class Saturator:
    """Even/odd harmonic warmth, mix controllable, with DC removal."""

    def __init__(self, fs: float, mix: float = 0.35, drive_db: float = 6.0):
        self.mix = float(np.clip(mix, 0.0, 1.0))
        self.drive = db_to_lin(drive_db)
        self.norm = 1.0 / self.drive  # unity small-signal gain
        self.hp = Biquad.highpass(fs, 25.0, q=0.7071)

    def process(self, x: np.ndarray) -> np.ndarray:
        if self.mix <= 0.0:
            return x
        wet = np.tanh(x * self.drive) * self.norm
        wet = self.hp.process(wet.astype(np.float32, copy=False))
        return ((1.0 - self.mix) * x + self.mix * wet).astype(np.float32, copy=False)


class DeEsser:
    """Dynamic 5-9 kHz reduction driven by the band envelope."""

    def __init__(self, fs: float, amount: float = 0.45, threshold_db: float = -34.0):
        self.amount = float(np.clip(amount, 0.0, 1.0))
        self.threshold = db_to_lin(threshold_db)
        self.bands = FilterChain([
            Biquad.highpass(fs, 4800.0, q=0.7071),
            Biquad.highpass(fs, 4800.0, q=0.7071),  # 24 dB/oct below 4.8 kHz
            Biquad.lowpass(fs, 9000.0, q=0.7071),
            Biquad.lowpass(fs, 9000.0, q=0.7071),
        ])
        self.env = 0.0
        self.attack = math.exp(-1.0 / (fs * 0.002))
        self.release = math.exp(-1.0 / (fs * 0.080))

    def process(self, x: np.ndarray, level_hint: float | None = None) -> np.ndarray:
        if self.amount <= 0.0:
            return x
        # The engine already has the ERB band powers. When the top band is far
        # below the threshold there is nothing to de-ess, so skip four filters.
        if level_hint is not None and level_hint < self.threshold * 0.8:
            self.env *= self.release
            self.bands.reset()   # no stale band state when sibilance returns
            return x
        band = self.bands.process(x)
        level = float(np.sqrt(np.mean(band * band) + 1e-12))
        coef = self.attack if level > self.env else self.release
        self.env = coef * self.env + (1.0 - coef) * level
        over = max(0.0, self.env / max(self.threshold, 1e-9) - 1.0)
        reduce = 1.0 - self.amount * min(1.0, over / 3.0)
        if reduce >= 0.999:
            return x
        return (x - (1.0 - reduce) * band).astype(np.float32, copy=False)
