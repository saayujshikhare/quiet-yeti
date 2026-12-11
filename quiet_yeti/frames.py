"""Turn clean/noise audio pairs into network features and mask targets.

Used by the training data builder and by the checks, so training and runtime
share exactly one definition of a frame.
"""

import numpy as np

from .config import FFT_SIZE, HOP, N_BANDS, SAMPLE_RATE
from .features import FeatureExtractor
from .stft import StreamingSTFT


def analyze(clean: np.ndarray, noise: np.ndarray,
            fs: int = SAMPLE_RATE) -> dict:
    """Compute features of (clean + noise) and ideal mask targets."""
    n = min(clean.size, noise.size)
    total = int(np.ceil(n / HOP) * HOP)
    c = np.zeros(total, dtype=np.float32)
    d = np.zeros(total, dtype=np.float32)
    c[:n] = clean[:n]
    d[:n] = noise[:n]
    mixed = c + d

    stft_m = StreamingSTFT(FFT_SIZE, HOP, fs)
    stft_c = StreamingSTFT(FFT_SIZE, HOP, fs)
    stft_n = StreamingSTFT(FFT_SIZE, HOP, fs)
    feats = FeatureExtractor(fs, HOP, FFT_SIZE, N_BANDS)
    fb = feats.fb

    rows, targets, vads = [], [], []
    for start in range(0, total, HOP):
        block = mixed[start:start + HOP]
        spec = stft_m.push(block)
        power = spec.real ** 2 + spec.imag ** 2
        fvec, _ = feats.process(power)

        spec_c = stft_c.push(c[start:start + HOP])
        spec_n = stft_n.push(d[start:start + HOP])
        power_c = spec_c.real ** 2 + spec_c.imag ** 2
        power_n = spec_n.real ** 2 + spec_n.imag ** 2
        pc = np.maximum(fb @ power_c, 1e-12)
        pn = np.maximum(fb @ power_n, 1e-12)

        target = np.sqrt(pc) / (np.sqrt(pc) + np.sqrt(pn))
        vad = 1.0 if pc.sum() > 0.6 * pn.sum() else 0.0
        rows.append(fvec)
        targets.append(target.astype(np.float32))
        vads.append(vad)
    if not rows:
        return {"X": np.zeros((0, 99), np.float32),
                "gains": np.zeros((0, N_BANDS), np.float32),
                "vad": np.zeros(0, np.float32)}
    return {
        "X": np.stack(rows).astype(np.float32),
        "gains": np.stack(targets).astype(np.float32),
        "vad": np.asarray(vads, dtype=np.float32),
    }
