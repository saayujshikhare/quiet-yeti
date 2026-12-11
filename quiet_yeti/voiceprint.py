"""Speaker gate: keep the enrolled voice, duck everything else.

Method: each frame is reduced to a smoothed ERB band shape (32 log energies
minus their mean). A small diagonal model of the enrolled speaker is scored
against a background model of many other speakers. The log-likelihood ratio,
plus pitch compatibility and the denoiser's speech probability, drives a smooth
gate.

This is a light personal-VAD, not a full target-speaker extractor. It separates
different voices (pitch, timbre, formants) well; two very similar voices can
still partly pass.
"""

import json
import math
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np

from .config import SAMPLE_RATE, HOP, FFT_SIZE, N_BANDS
from .features import FeatureExtractor
from .filters import db_to_lin
from .stft import StreamingSTFT

BG_PATH = Path(__file__).resolve().parent.parent / "models" / "voice_background.npz"
SHAPE_TAU = 0.25       # seconds of band smoothing before comparison


def estimate_f0(frame: np.ndarray, fs: int = SAMPLE_RATE,
                f_min: float = 70.0, f_max: float = 400.0) -> tuple[float, float]:
    """Autocorrelation pitch: returns (hz, strength). hz is 0 when unvoiced."""
    x = np.asarray(frame, dtype=np.float64)
    x = x - x.mean()
    if float(np.mean(x * x)) < 1e-8:
        return 0.0, 0.0
    n = x.size
    y = x * np.hanning(n)
    spec = np.fft.rfft(y, 2 * n)
    ac = np.fft.irfft(spec.real ** 2 + spec.imag ** 2, 2 * n)[:n]
    ac /= ac[0] + 1e-12
    lo = max(2, int(fs / f_max))
    hi = min(n - 1, int(fs / f_min))
    if hi <= lo + 2:
        return 0.0, 0.0
    seg = ac[lo:hi]
    idx = int(np.argmax(seg))
    strength = float(seg[idx])
    lag = float(lo + idx)
    if 0 < idx < seg.size - 1:
        a, b, c = seg[idx - 1], seg[idx], seg[idx + 1]
        denom = a - 2.0 * b + c
        if abs(denom) > 1e-9:
            lag += 0.5 * (a - c) / denom
    if strength < 0.28 or lag <= 1.0:
        return 0.0, max(0.0, strength)
    return float(fs / lag), strength


def load_background(path: Path | str = BG_PATH) -> tuple[np.ndarray, np.ndarray]:
    path = Path(path)
    if path.exists():
        data = np.load(str(path))
        mu = np.asarray(data["mu"], dtype=np.float64).ravel()
        sd = np.maximum(np.asarray(data["sd"], dtype=np.float64).ravel(), 0.5)
        if mu.size == N_BANDS:
            return mu, sd
    return np.zeros(N_BANDS, dtype=np.float64), np.ones(N_BANDS, dtype=np.float64)


def shape_of(log_bands: np.ndarray) -> np.ndarray:
    return log_bands - float(np.mean(log_bands))


def _smooth_rows(mat: np.ndarray, tau_s: float = SHAPE_TAU) -> np.ndarray:
    alpha = math.exp(-(HOP / SAMPLE_RATE) / tau_s)
    out = np.empty_like(mat)
    cur = mat[0].astype(np.float64).copy()
    for i in range(mat.shape[0]):
        cur = alpha * cur + (1.0 - alpha) * mat[i]
        out[i] = cur
    return out


@dataclass
class Voiceprint:
    mu: list
    sd: list
    llr_tau: float
    llr_scale: float
    f0_med: float
    f0_log_std: float
    llr_mean: float
    llr_std: float
    voiced_s: float
    name: str = "me"
    created: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M"))
    fs: int = SAMPLE_RATE
    n_bands: int = N_BANDS
    version: int = 2

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(asdict(self), fh, indent=1)

    @classmethod
    def load(cls, path: str) -> "Voiceprint":
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        allowed = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in allowed})


def _frames(audio: np.ndarray, fs: int):
    """Yield (log_bands, flatness, snr_db, f0, f0_strength) per frame."""
    stft = StreamingSTFT(FFT_SIZE, HOP, fs)
    feats = FeatureExtractor(fs, HOP, FFT_SIZE, N_BANDS)
    total = int(np.ceil(audio.size / HOP) * HOP)
    padded = np.zeros(total, dtype=np.float32)
    padded[:audio.size] = audio
    for start in range(0, total, HOP):
        spec = stft.push(padded[start:start + HOP])
        _, info = feats.process(spec.real ** 2 + spec.imag ** 2)
        f0, strength = estimate_f0(stft.buf, fs)
        yield info["log_bands"], info["flatness"], info["snr_db"], f0, strength


def build_voiceprint(audio: np.ndarray, fs: int = SAMPLE_RATE,
                     name: str = "me", skip_s: float = 0.35) -> Voiceprint:
    """Learn a speaker model from a few seconds of speech."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    skip_frames = int(skip_s * fs / HOP)
    log_rows, keep, f0s = [], [], []
    for i, (logb, flatness, snr_db, f0, strength) in enumerate(_frames(audio, fs)):
        log_rows.append(logb)
        selected = (i >= skip_frames and strength >= 0.4
                    and flatness <= 0.45 and snr_db >= 2.0)
        keep.append(selected)
        if selected and f0 > 0:
            f0s.append(f0)
    if sum(keep) < 80:
        raise ValueError(
            f"not enough voiced frames ({sum(keep)}). Speak for at least 6 s, "
            "closer to the mic, in a quiet room.")

    # smooth every frame first (exactly like live use), then select voiced ones
    mat = _smooth_rows(np.stack(log_rows))
    shapes = mat[np.asarray(keep)]
    shapes = shapes - shapes.mean(axis=1, keepdims=True)
    mu = shapes.mean(axis=0)
    bg_mu, bg_sd = load_background()
    sd = np.maximum(shapes.std(axis=0), 0.35 * bg_sd)
    llr = 0.5 * ((((shapes - bg_mu) ** 2) / (bg_sd ** 2)
                  - ((shapes - mu) ** 2) / (sd ** 2)).sum(axis=1))
    f0_med = float(np.median(f0s)) if f0s else 0.0
    if f0s and f0_med > 0:
        logs = np.log(np.array(f0s, dtype=np.float64) / f0_med)
        f0_log_std = float(max(np.std(logs), 0.05))
    else:
        f0_log_std = 0.0
    return Voiceprint(
        mu=[float(x) for x in mu],
        sd=[float(x) for x in sd],
        # 10th percentile: 90% of the user's own frames score clearly above it
        llr_tau=float(np.percentile(llr, 10)),
        # sharp decision region; empirical optimum on held-out speakers
        llr_scale=float(max(0.30 * np.std(llr), 0.8)),
        f0_med=f0_med,
        f0_log_std=f0_log_std,
        llr_mean=float(np.mean(llr)),
        llr_std=float(np.std(llr)),
        voiced_s=sum(keep) * HOP / fs,
        name=name,
    )


def calibrate_voiceprint(vp: Voiceprint, audio: np.ndarray,
                         fs: int = SAMPLE_RATE, quantile: float = 8.0,
                         margin: float = 0.25) -> Voiceprint:
    """Re-set the gate threshold on the recording itself.

    The enrolled speaker must pass with no attenuation, even if the recording
    is a little noisy. We measure the score distribution on the same frames and
    put the threshold in its lower tail.
    """
    stft = StreamingSTFT(FFT_SIZE, HOP, fs)
    feats = FeatureExtractor(fs, HOP, FFT_SIZE, N_BANDS)
    gate = SpeakerGate(vp, fs)
    total = int(np.ceil(audio.size / HOP) * HOP)
    padded = np.zeros(total, dtype=np.float32)
    padded[:audio.size] = audio
    llrs = []
    for start in range(0, total, HOP):
        spec = stft.push(padded[start:start + HOP])
        _, info = feats.process(spec.real ** 2 + spec.imag ** 2)
        _, strength = estimate_f0(stft.buf, fs)
        gate.probability(info["log_bands"])
        if strength > 0.4 and info["flatness"] < 0.45:
            llrs.append(gate.last_llr)
    if len(llrs) < 60:
        return vp
    vp.llr_tau = float(np.percentile(llrs, quantile) - margin * vp.llr_scale)
    return vp


class SpeakerGate:
    """Smooth same-voice gate: LLR against the speaker model, pitch, VAD."""

    def __init__(self, vp: Voiceprint, fs: int = SAMPLE_RATE,
                 floor_db: float = -28.0, strictness: float = 0.5):
        if len(vp.mu) != N_BANDS or len(vp.sd) != N_BANDS:
            raise ValueError("voiceprint was built for a different band count")
        self.vp = vp
        self.mu = np.asarray(vp.mu, dtype=np.float64)
        self.sd = np.maximum(np.asarray(vp.sd, dtype=np.float64), 0.05)
        self.bg_mu, self.bg_sd = load_background()
        self.floor_lin = db_to_lin(floor_db)
        self.strictness = float(np.clip(strictness, 0.0, 1.0))
        frame_s = HOP / fs
        self.shape_alpha = math.exp(-frame_s / SHAPE_TAU)
        self.attack = math.exp(-frame_s / 0.012)
        self.release = math.exp(-frame_s / 0.150)
        self.hold_frames = int(round(0.25 / frame_s))
        self.prob_alpha = math.exp(-frame_s / 0.120)
        self.f0_med = vp.f0_med
        self.f0_log_std = max(vp.f0_log_std, 0.06)
        self.reset()

    def reset(self):
        self.smooth_bands = None
        self.gain = 1.0
        self.prob = 1.0
        self.prob_slow = None
        self.hold = 0
        self.last_llr = 0.0

    def probability(self, log_bands: np.ndarray) -> float:
        """How much this frame looks like the enrolled speaker (0..1)."""
        x = np.asarray(log_bands, dtype=np.float64)
        if self.smooth_bands is None:
            self.smooth_bands = x.copy()
        else:
            self.smooth_bands = self.shape_alpha * self.smooth_bands + \
                (1.0 - self.shape_alpha) * x
        shape = self.smooth_bands - self.smooth_bands.mean()
        d_bg = (((shape - self.bg_mu) / self.bg_sd) ** 2).sum()
        d_sp = (((shape - self.mu) / self.sd) ** 2).sum()
        llr = 0.5 * (d_bg - d_sp)
        self.last_llr = float(llr)
        tau = self.vp.llr_tau + self.strictness * 0.5 * self.vp.llr_scale
        scale = max(self.vp.llr_scale, 0.5)
        return float(1.0 / (1.0 + math.exp(-(llr - tau) / scale)))

    def process(self, log_bands: np.ndarray, f0: float, f0_strength: float,
                vad: float) -> tuple[float, float]:
        p = self.probability(log_bands)

        if f0 > 0 and self.f0_med > 0 and f0_strength > 0.45:
            log2d = math.log2(f0 / self.f0_med)
            d = abs(log2d - round(log2d))  # octave tolerant
            pitch = math.exp(-0.5 * (d / 0.16) ** 2)
            p *= 0.92 + 0.08 * pitch
        elif f0_strength < 0.30:
            p *= 0.92  # unvoiced: weaker evidence, do not chop consonants

        # the speaker score decides; speech presence only nudges it
        p *= 0.86 + 0.14 * float(np.clip(vad, 0.0, 1.0))
        self.prob = float(np.clip(p, 0.0, 1.0))

        # one short bad frame must not chop a word
        if self.prob_slow is None:
            self.prob_slow = self.prob
        else:
            self.prob_slow = self.prob_alpha * self.prob_slow + \
                (1.0 - self.prob_alpha) * self.prob
        p_gate = max(self.prob_slow, 0.80 * self.prob)

        # no attenuation at all once the match is clear
        knee = min(1.0, max(0.0, (p_gate - 0.15) / 0.55))
        target = self.floor_lin + (1.0 - self.floor_lin) * (knee ** 1.1)
        self.hold = self.hold_frames if p_gate > 0.45 else max(0, self.hold - 1)
        if self.hold > 0:
            target = max(target, 0.45)
        if target < self.gain:
            self.gain = self.attack * self.gain + (1.0 - self.attack) * target
        else:
            self.gain = self.release * self.gain + (1.0 - self.release) * target
        return float(self.gain), self.prob
