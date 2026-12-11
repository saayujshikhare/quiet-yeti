"""Synthetic 'Blue Yeti' input so the chain can be tried without a mic.

It feeds a target speaker, a second (intruder) speaker and silence, and adds
hiss, hum, fan, desk knocks and keyboard clicks. The audio lives in assets/.
"""

import random
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).resolve().parent.parent / "assets"


def _load_mono(path: Path, fs: int = 48000) -> np.ndarray:
    import soundfile as sf
    if not path.exists():
        return np.zeros(fs, dtype=np.float32)
    audio, rate = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if rate != fs:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(rate, fs)
        audio = resample_poly(audio, fs // g, rate // g)
    return np.asarray(audio, dtype=np.float32)


class DemoSource:
    """Deterministic, loopable scenes with an intruder voice."""

    def __init__(self, fs: int = 48000, seed: int = 7, model_ok: bool = True):
        self.fs = fs
        self.rng = np.random.default_rng(seed)
        self.target = _load_mono(ASSETS / "demo_speech.wav", fs)
        self.intruder = _load_mono(ASSETS / "demo_intruder.wav", fs)
        if self.target.size == 0:
            self.target = self._fallback_voice(6.0)
        if self.intruder.size == 0:
            self.intruder = self._fallback_voice(6.0, f0=210.0)
        self.block = 256
        self.pos = 0
        self.scene = self._build_scene()
        self.scene_pos = 0
        self.segment = "silence"
        self.noise = np.zeros(fs * 2, dtype=np.float32)
        self.noise_pos = 0
        self._fill_noise()

    def _fallback_voice(self, seconds: float, f0: float = 125.0) -> np.ndarray:
        fs = self.fs
        n = int(seconds * fs)
        t = np.arange(n) / fs
        env = 0.5 + 0.5 * np.sin(2 * np.pi * 0.7 * t)
        carrier = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 12))
        formant = np.sin(2 * np.pi * 700 * t) * 0.4 + np.sin(2 * np.pi * 1200 * t) * 0.2
        return (0.06 * carrier * formant * env).astype(np.float32)

    def _build_scene(self) -> list[tuple[str, float]]:
        scenes = [("target", 0.0), ("speech", 4.0), ("silence", 2.0),
                  ("speech", 4.0), ("silence", 1.5), ("intruder", 4.0),
                  ("silence", 2.0), ("speech", 5.0), ("silence", 3.0)]
        return scenes

    def _fill_noise(self):
        rng = self.rng
        n = self.noise.size
        hiss = rng.standard_normal(n) * 0.0009
        # crude high pass so the hiss sits above the voice band
        hiss = np.diff(hiss, prepend=0.0)
        hum = sum(0.0012 / k * np.sin(2 * np.pi * 60 * k * np.arange(n) / self.fs)
                  for k in range(1, 6))
        self.noise = (hiss + hum).astype(np.float32)

    def enroll_audio(self, seconds: float = 10.0) -> np.ndarray:
        """Noisy target-only speech, just like a real enrollment recording."""
        rng = np.random.default_rng(11)
        chunks = []
        need = int(seconds * self.fs)
        pos = 0
        while need > 0:
            take = min(need, self.target.size - pos)
            chunks.append(self.target[pos:pos + take] + self._noise_like(take, rng))
            need -= take
            pos = 0 if pos + take >= self.target.size else pos + take
        audio = np.concatenate(chunks)
        n = audio.size
        t = np.arange(n) / self.fs
        clicks = np.zeros(n, dtype=np.float32)
        for start in rng.integers(0, n - 2000, size=8):
            length = 300
            clicks[start:start + length] += (rng.standard_normal(length)
                                             * np.exp(-np.linspace(0, 7, length)) * 0.12)
        audio = audio + 0.0009 * np.sin(2 * np.pi * 60 * t).astype(np.float32)
        return (audio + clicks).astype(np.float32)

    def _noise_like(self, n: int, rng) -> np.ndarray:
        return (rng.standard_normal(n) * 0.0016).astype(np.float32)

    def _advance(self, n: int):
        out = np.zeros(n, dtype=np.float32)
        written = 0
        rng = np.random.default_rng(self.scene_pos + 100)
        while written < n:
            if self.scene_pos >= len(self.scene):
                self.scene_pos = 0
                self.pos = 0
            kind, dur = self.scene[self.scene_pos]
            frames = int(dur * self.fs)
            if self.pos >= frames:
                self.scene_pos += 1
                self.pos = 0
                continue
            take = min(n - written, frames - self.pos)
            self.segment = kind
            if kind in ("speech", "target"):
                src = self.target
                start = self.pos % max(1, src.size - take)
                out[written:written + take] = src[start:start + take] * 0.55
            elif kind == "intruder":
                src = self.intruder
                start = self.pos % max(1, src.size - take)
                out[written:written + take] = src[start:start + take] * 0.60
            self.pos += take
            written += take
        return out

    def next_block(self) -> np.ndarray:
        n = self.block
        voice = self._advance(n)
        noise = self.noise[self.noise_pos:self.noise_pos + n]
        if noise.size < n:
            self.noise_pos = 0
            noise = self.noise[:n]
        self.noise_pos += n
        # occasional click and knock
        if random.random() < 0.0025:
            click = np.random.default_rng().standard_normal(n) * np.exp(
                -np.linspace(0, 6, n)) * 0.10
            voice = voice + click.astype(np.float32)
        return (voice + noise * 0.7).astype(np.float32)

    def state(self) -> dict:
        return {"demo": True, "segment": self.segment}
