"""Small speech-quality metrics (no heavy dependencies)."""

import numpy as np
from scipy.signal import resample_poly


def si_sdr(reference: np.ndarray, estimate: np.ndarray) -> float:
    ref = np.asarray(reference, dtype=np.float64)
    est = np.asarray(estimate, dtype=np.float64)
    n = min(ref.size, est.size)
    ref, est = ref[:n], est[:n]
    ref = ref - ref.mean()
    est = est - est.mean()
    alpha = float(np.dot(est, ref) / (np.dot(ref, ref) + 1e-12))
    target = alpha * ref
    noise = est - target
    return float(10.0 * np.log10((np.sum(target ** 2) + 1e-12)
                                 / (np.sum(noise ** 2) + 1e-12)))


def stoi_score(reference: np.ndarray, estimate: np.ndarray, fs: int = 48000) -> float:
    try:
        from pystoi import stoi
    except Exception:
        return float("nan")
    if fs != 16000:
        g = np.gcd(fs, 16000)
        reference = resample_poly(reference, 16000 // g, fs // g)
        estimate = resample_poly(estimate, 16000 // g, fs // g)
    n = min(reference.size, estimate.size)
    return float(stoi(reference[:n].astype(np.float64),
                      estimate[:n].astype(np.float64), 16000, extended=False))


def snr_db(reference: np.ndarray, estimate: np.ndarray) -> float:
    n = min(reference.size, estimate.size)
    ref = np.asarray(reference[:n], dtype=np.float64)
    est = np.asarray(estimate[:n], dtype=np.float64)
    a = float(np.dot(est, ref) / (np.dot(ref, ref) + 1e-12))
    err = est - a * ref
    return float(10.0 * np.log10((np.sum((a * ref) ** 2) + 1e-12)
                                 / (np.sum(err ** 2) + 1e-12)))


def band_db(x: np.ndarray) -> float:
    return float(20.0 * np.log10(np.sqrt(np.mean(np.asarray(x) ** 2) + 1e-12)))
