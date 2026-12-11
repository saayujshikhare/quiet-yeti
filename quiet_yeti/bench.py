"""Throughput and cleanup measurement on a synthetic Yeti signal."""

import time
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).resolve().parent.parent / "assets"


def _voice(seconds: float, fs: int) -> np.ndarray:
    import soundfile as sf
    path = ASSETS / "demo_speech.wav"
    if not path.exists():
        t = np.arange(int(seconds * fs)) / fs
        return (0.05 * np.sin(2 * np.pi * 130 * t)).astype(np.float32)
    audio, rate = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if rate != fs:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(rate, fs)
        audio = resample_poly(audio, fs // g, rate // g)
    need = int(seconds * fs)
    reps = int(np.ceil(need / max(audio.size, 1)))
    return np.tile(audio, reps)[:need].astype(np.float32)


def run_bench(engine, seconds: float = 20.0) -> dict:
    from .config import BLOCK, HOP, SAMPLE_RATE

    fs = engine.fs
    rng = np.random.default_rng(3)
    voice = _voice(seconds, fs)
    noise = rng.standard_normal(voice.size).astype(np.float32) * 0.004
    noise += (0.002 * np.sin(2 * np.pi * 60 * np.arange(voice.size) / fs)).astype(np.float32)
    fade = np.ones_like(voice)
    fade[:fs // 2] = np.linspace(0, 1, fs // 2)
    fade[-fs // 2:] = np.linspace(1, 0, fs // 2)
    voice = voice * fade * 0.7
    mixed = voice + noise

    engine.reset()
    block = HOP
    times = []
    out = np.empty_like(mixed)
    for start in range(0, mixed.size - block + 1, block):
        t0 = time.perf_counter()
        y = engine.process(mixed[start:start + block])
        times.append(time.perf_counter() - t0)
        out[start:start + block] = y
    times = np.asarray(times)
    proc = float(times.sum())
    rtfs = times / (BLOCK / fs)
    delay = engine.stft.latency_samples
    shifted = np.concatenate([out[delay:], np.zeros(delay, np.float32)])[:mixed.size]

    def db(x):
        return 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12)

    quiet = slice(int(0.02 * fs), int(0.35 * fs))
    active = slice(int(0.8 * fs), int(min(4.0 * fs, mixed.size)))
    return {
        "audio_seconds": round(times.size * BLOCK / fs, 2),
        "process_seconds": round(proc, 3),
        "rtf_mean": round(float(rtfs.mean()), 4),
        "rtf_p95": round(float(np.percentile(rtfs, 95)), 4),
        "cpu_percent_one_core": round(100.0 * float(rtfs.mean()), 1),
        "latency_ms": round(float(1000.0 * engine.stft.latency_samples / fs), 1),
        "noise_change_db": round(float(db(shifted[quiet]) - db(mixed[quiet])), 1),
        "voice_change_db": round(float(db(shifted[active]) - db(mixed[active])), 1),
        "model": bool(engine.model_ok),
        "frames": int(engine.frames),
        "sample_rate": int(fs),
    }
