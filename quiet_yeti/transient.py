"""Sharp noise suppressor: keys, mouse clicks, taps, knocks, plosive spikes.

Two band detectors watch for sudden energy jumps that are short and broadband
(high frequency) or low thumps (below 200 Hz). Each detection applies a short
ducked window with a smooth release, so the click body is removed instead of
being smeared into a hiss burst by the denoiser.
"""

import math

import numpy as np


class TransientGate:
    def __init__(self, fs: int = 48000, hop: int = 256,
                 attenuation_db: float = -22.0, sensitivity: float = 1.0,
                 hold_ms: float = 18.0, release_ms: float = 70.0):
        self.fs = fs
        self.hop = hop
        self.attenuation_db = float(attenuation_db)
        self.sensitivity = float(sensitivity)
        self.hold_frames = max(1, int(round(hold_ms / 1000.0 * fs / hop)))
        self.release_coef = math.exp(-hop / (fs * release_ms / 1000.0))
        self.frame_s = hop / fs
        # fast (35 ms) and slow (350 ms) envelopes per detector
        self.fast_hf = 0.0
        self.slow_hf = 0.0
        self.fast_lf = 0.0
        self.slow_lf = 0.0
        self.hold = 0
        self.env = 0.0
        self.initialised = False
        self.last_trigger = 0.0
        self._hf = None
        self._lf = None
        self._nfreqs = 0

    def reset(self):
        self.fast_hf = self.slow_hf = self.fast_lf = self.slow_lf = 0.0
        self.hold = 0
        self.env = 0.0
        self.initialised = False

    def process(self, freqs: np.ndarray, power: np.ndarray,
                flatness: float = 0.0) -> tuple[float, bool]:
        """Return a linear gain for this frame and whether a click was found."""
        if self._hf is None or self._nfreqs != freqs.size:
            # bin edges are fixed per FFT size; slices avoid a mask + gather
            self._hf = slice(int(np.searchsorted(freqs, 2000.0)),
                             int(np.searchsorted(freqs, 9000.0, side="right")))
            self._lf = slice(0, int(np.searchsorted(freqs, 200.0, side="right")))
            self._nfreqs = freqs.size
        hf = float(power[self._hf].mean()) + 1e-12
        lf = float(power[self._lf].mean()) + 1e-12
        if not self.initialised:
            self.fast_hf = self.slow_hf = hf
            self.fast_lf = self.slow_lf = lf
            self.initialised = True
            self.env = 1.0
            return 1.0, False

        a_fast = 0.25
        a_slow = 0.02
        self.fast_hf = (1 - a_fast) * self.fast_hf + a_fast * hf
        self.slow_hf = (1 - a_slow) * self.slow_hf + a_slow * hf
        self.fast_lf = (1 - a_fast) * self.fast_lf + a_fast * lf
        self.slow_lf = (1 - a_slow) * self.slow_lf + a_slow * lf

        # ratios in dB: a click is a short broadband jump, a knock is a low thump
        hf_jump = 10.0 * math.log10((self.fast_hf + 1e-12) / (self.slow_hf + 1e-12))
        lf_jump = 10.0 * math.log10((self.fast_lf + 1e-12) / (self.slow_lf + 1e-12))
        # clicks are flat bursts: either HF-dominant, or flat enough that a
        # speech onset (which is tonal) cannot explain them
        hf_trigger = (hf_jump > 7.0 / self.sensitivity
                      and flatness > 0.28
                      and ((hf_jump - lf_jump) > 2.0 or flatness > 0.50))
        # knocks and cable taps: low band jumps, high band does not
        lf_trigger = (lf_jump > 10.0 / self.sensitivity
                      and (lf_jump - hf_jump) > 3.0)
        if hf_trigger or lf_trigger:
            self.hold = self.hold_frames
            self.last_trigger = float(max(hf_jump, lf_jump))
        else:
            self.last_trigger = 0.0

        target = 10.0 ** (self.attenuation_db / 20.0) if self.hold > 0 else 1.0
        if self.hold > 0:
            self.hold -= 1

        if target < self.env:            # instant duck
            self.env = target
        else:                            # smooth release
            self.env = 1.0 - (1.0 - self.env) * self.release_coef
            if self.env > target:
                self.env = min(self.env, target)
        return float(self.env), bool(hf_trigger or lf_trigger)
