"""Shared feature extractor: identical maths for training and live inference.

The network sees 32 ERB bands spanning 60 Hz to 8 kHz at 48 kHz. For every
frame we build:
  z     32  causally normalised log band energy
  r     32  band energy above the tracked noise floor (nats / 6)
  dz    32  frame-to-frame difference of z
  aux    3  loudness, spectral flatness, positive flux
Total 99 inputs.
"""

import math

import numpy as np

N_FEATURES = 99
N_AUX = 3


def erb_rate(f: np.ndarray) -> np.ndarray:
    return 21.4 * np.log10(1.0 + f / 229.0)


def erb_inv(e: np.ndarray) -> np.ndarray:
    return 229.0 * (10.0 ** (e / 21.4) - 1.0)


def erb_filterbank(fs: int, n_fft: int, n_bands: int = 32,
                   f_min: float = 60.0, f_max: float | None = None) -> np.ndarray:
    """Triangular ERB filters, each normalised to unit sum.

    The default span ends at 8 kHz because the training speech is 16 kHz.
    At 48 kHz the top band gain is extended to 24 kHz by the engine, so hiss
    above 8 kHz follows the decision made on the top speech band.
    """
    n_bins = n_fft // 2 + 1
    freqs = np.linspace(0.0, fs / 2.0, n_bins)
    f_max = f_max if f_max is not None else min(8000.0, fs / 2.0)
    edges = erb_inv(np.linspace(erb_rate(f_min), erb_rate(f_max), n_bands + 2))
    fb = np.zeros((n_bands, n_bins), dtype=np.float32)
    for b in range(n_bands):
        lo, mid, hi = edges[b], edges[b + 1], edges[b + 2]
        rise = (freqs - lo) / max(mid - lo, 1e-6)
        fall = (hi - freqs) / max(hi - mid, 1e-6)
        tri = np.clip(np.minimum(rise, fall), 0.0, None)
        if tri.sum() <= 0:
            tri[np.argmin(np.abs(freqs - mid))] = 1.0
        fb[b] = tri / tri.sum()
    return fb


class FeatureExtractor:
    """Causal, stateful, allocation-light feature builder."""

    def __init__(self, fs: int = 48000, hop: int = 256, n_fft: int = 1024,
                 n_bands: int = 32, tau_s: float = 1.0,
                 noise_tau_s: float = 0.9):
        self.fs = fs
        self.hop = hop
        self.n_bands = n_bands
        self.fb = erb_filterbank(fs, n_fft, n_bands, f_min=60.0,
                                 f_max=min(8000.0, fs / 2.0))
        self.alpha = math.exp(-hop / (fs * tau_s))
        self.noise_alpha = math.exp(-hop / (fs * noise_tau_s))
        self.reset()

    def reset(self):
        b = self.n_bands
        self.mean = np.zeros(b, dtype=np.float64)
        self.var = np.ones(b, dtype=np.float64)
        self.log_bands = np.zeros(b, dtype=np.float64)
        self.prev_z = np.zeros(b, dtype=np.float64)
        self.prev_log = np.zeros(b, dtype=np.float64)
        self.noise_pow = None
        self.loud_mean = 0.0
        self.loud_var = 1.0
        self.initialised = False
        self.noise_ready = False

    def reset_noise(self):
        self.noise_pow = None
        self.noise_ready = False

    def band_power(self, power_spectrum: np.ndarray) -> np.ndarray:
        return self.fb @ power_spectrum

    def process(self, power_spectrum: np.ndarray) -> tuple[np.ndarray, dict]:
        """Return the 99-dim feature vector and useful diagnostics."""
        band = np.maximum(self.band_power(power_spectrum), 1e-12)
        logb = np.log(band)

        if not self.initialised:
            self.mean[:] = logb
            self.log_bands[:] = logb
            self.prev_log[:] = logb
            self.prev_z[:] = 0.0
            self.noise_pow = band.copy()
            self.initialised = True
            self.noise_ready = True
            self.loud_mean = float(np.log(band.sum() + 1e-12))

        # causal statistics of the log bands
        self.mean = self.alpha * self.mean + (1.0 - self.alpha) * logb
        dev = logb - self.mean
        self.var = self.alpha * self.var + (1.0 - self.alpha) * (dev * dev)
        z = np.clip(dev / np.sqrt(self.var + 1e-3), -6.0, 6.0)

        # noise floor tracking: fast when the frame sits near the floor
        total = float(band.sum())
        noise_total = float(self.noise_pow.sum())
        if total < 2.0 * noise_total:
            n_alpha = 0.75
        else:
            n_alpha = 0.9995
        self.noise_pow = n_alpha * self.noise_pow + (1.0 - n_alpha) * band
        snr_nats = np.clip(logb - np.log(self.noise_pow + 1e-12), -6.0, 12.0)

        dz = np.clip(z - self.prev_z, -4.0, 4.0)

        loud = math.log(total + 1e-12)
        self.loud_mean = self.alpha * self.loud_mean + (1.0 - self.alpha) * loud
        ldev = loud - self.loud_mean
        self.loud_var = self.alpha * self.loud_var + (1.0 - self.alpha) * ldev * ldev
        loud_z = float(np.clip(ldev / math.sqrt(self.loud_var + 1e-3), -4.0, 4.0))

        # spectral flatness: geometric over arithmetic mean of the band powers
        band_norm = band / total
        flatness = float(np.clip(np.exp(np.mean(np.log(band_norm + 1e-12))
                                         + math.log(self.n_bands)), 0.0, 1.0))
        flux = float(np.clip(np.mean(np.maximum(0.0, logb - self.prev_log)) / 3.0, 0.0, 1.0))

        feats = np.empty(N_FEATURES, dtype=np.float32)
        feats[0:32] = z
        feats[32:64] = snr_nats / 6.0
        feats[64:96] = dz
        feats[96] = loud_z
        feats[97] = flatness
        feats[98] = flux

        info = {
            "bands": band,
            "log_bands": logb,
            "z": z,
            "snr_nats": snr_nats,
            "noise_pow": self.noise_pow,
            "flatness": flatness,
            "flux": flux,
            "loud": loud,
            "snr_db": float(10.0 * math.log10((total + 1e-12) / (noise_total + 1e-12))),
        }
        self.prev_z = z
        self.prev_log = logb
        self.log_bands = logb
        return feats, info
