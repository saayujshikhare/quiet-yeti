"""Real-time cleanup for a Blue Yeti microphone.

Chain: rumble/hum removal -> click suppressor -> neural denoiser ->
speaker gate (same voice only) -> warmth -> limiter.

The BLAS thread pool is pinned before NumPy loads. OpenBLAS otherwise reserves
hundreds of MB of address space and starts workers that a real-time audio
callback cannot use; one thread is faster here and keeps memory flat.

Engine is imported on first use, not with the package.  The tray app stays at a
few tens of MB while it waits, and loads NumPy only when a program asks for
audio.
"""

import os as _os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_var, "1")

from .config import PRESETS, Preset, SAMPLE_RATE, BLOCK, FFT_SIZE, HOP, N_BANDS

__all__ = [
    "Engine",
    "Preset",
    "PRESETS",
    "SAMPLE_RATE",
    "BLOCK",
    "FFT_SIZE",
    "HOP",
    "N_BANDS",
]

__version__ = "1.0.0"


def __getattr__(name):
    if name == "Engine":
        from .engine import Engine
        return Engine
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
