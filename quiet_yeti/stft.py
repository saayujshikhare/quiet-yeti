"""Block streaming STFT with 75% overlap and exact reconstruction."""

import numpy as np


class StreamingSTFT:
    """Frame-by-frame STFT/ISTFT for blocks of exactly HOP samples.

    The output is the input delayed by FFT_SIZE - HOP = 768 samples (16 ms at
    48 kHz). With a unit mask, output[n - 768] == input[n] to within float32
    error.
    """

    def __init__(self, n_fft: int = 1024, hop: int = 256, sample_rate: int = 48000):
        if n_fft % hop != 0:
            raise ValueError("n_fft must be a multiple of hop")
        self.n_fft = n_fft
        self.hop = hop
        self.sample_rate = sample_rate
        n = np.arange(n_fft)
        self.window = (0.5 - 0.5 * np.cos(2.0 * np.pi * n / n_fft)).astype(np.float32)
        self.overlap = int(round(n_fft / hop))
        # Sum of squared windows seen by every output sample; 1.5 for Hann at 75%.
        overlap_gain = sum(float(self.window[k * hop] ** 2)
                           for k in range(self.overlap))
        self.window_norm = 1.0 / max(overlap_gain, 1e-9)
        self.buf = np.zeros(n_fft, dtype=np.float32)
        self.ola = np.zeros(n_fft + hop, dtype=np.float32)
        self.freqs = np.fft.rfftfreq(n_fft, 1.0 / sample_rate).astype(np.float32)
        self.bins = self.freqs.size

    def reset(self):
        self.buf.fill(0.0)
        self.ola.fill(0.0)

    def push(self, block: np.ndarray) -> np.ndarray:
        """Add HOP samples, return the complex spectrum of the newest frame."""
        if block.shape[0] != self.hop:
            raise ValueError(f"expected {self.hop} samples, got {block.shape[0]}")
        self.buf[:-self.hop] = self.buf[self.hop:]
        self.buf[-self.hop:] = block
        return np.fft.rfft(self.buf * self.window)

    def synthesize(self, spectrum: np.ndarray) -> np.ndarray:
        """Overlap-add one frame, return the next HOP finished samples."""
        frame = np.fft.irfft(spectrum, self.n_fft).astype(np.float32) * self.window
        self.ola[:self.n_fft] += frame
        out = self.ola[:self.hop] * self.window_norm
        self.ola[:-self.hop] = self.ola[self.hop:]
        self.ola[-self.hop:] = 0.0
        return out

    @property
    def latency_samples(self) -> int:
        # the synthesis window is zero at a frame's first sample, and that
        # sample already has all of its contributions from earlier frames
        return self.n_fft - self.hop
