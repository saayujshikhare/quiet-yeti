"""The real-time chain.

signal -> DC block, rumble high-pass, hum notches
       -> streaming STFT
       -> click / thump gate (band energy jumps)
       -> GRU mask denoiser (32 ERB bands, gains applied to all FFT bins)
       -> same-voice gate (template + pitch + speech probability)
       -> overlap-add
       -> warmth: low shelf, saturation, air, de-esser, limiter
"""

import math
import threading
import time
from pathlib import Path

import numpy as np

from .config import (BLOCK, FFT_SIZE, HOP, LATENCY_SAMPLES, N_BANDS, PRESETS,
                     SAMPLE_RATE, Preset)
from .features import FeatureExtractor, erb_filterbank, erb_inv, erb_rate
from .filters import (DeEsser, FilterChain, Saturator, SoftLimiter, Biquad,
                      db_to_lin, dc_block, hum_chain)
from .model import StreamingMaskNet
from .stft import StreamingSTFT
from .transient import TransientGate
from .voiceprint import SpeakerGate, Voiceprint, estimate_f0

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "quiet_yeti.npz"
BAND_F_MAX = 8000.0


def band_centers(fs: int, n_fft: int, n_bands: int = N_BANDS,
                 f_min: float = 60.0, f_max: float = BAND_F_MAX) -> np.ndarray:
    edges = erb_inv(np.linspace(erb_rate(f_min), erb_rate(f_max), n_bands + 2))
    return np.array([(edges[i] + edges[i + 1]) / 2.0 for i in range(1, n_bands + 1)],
                    dtype=np.float64)


class Engine:
    """Frame-synchronous processor. One block in, one block out."""

    def __init__(self, preset: str | Preset = "podcast",
                 model_path: str | Path | None = None,
                 profile_path: str | Path | None = None,
                 fs: int = SAMPLE_RATE):
        self.fs = fs
        self.block = BLOCK
        self.preset = PRESETS[preset] if isinstance(preset, str) else preset
        self.stft = StreamingSTFT(FFT_SIZE, HOP, fs)
        self.feats = FeatureExtractor(fs, HOP, FFT_SIZE, N_BANDS)
        self.band_centers = band_centers(fs, FFT_SIZE, N_BANDS)
        # one-sided FFT power to mean-square of the (windowed) time signal
        self._power_scale = 2.0 / (FFT_SIZE * float(np.sum(self.stft.window ** 2)))
        self.net = None
        self.model_meta: dict = {}
        self.model_ok = False
        self.model_path = Path(model_path) if model_path else MODEL_PATH
        self._load_model()

        self.dc_state = np.zeros(1, dtype=np.float32)
        self.gain_db = np.zeros(self.stft.bins, dtype=np.float32)
        self._deess_lo = int(np.searchsorted(self.band_centers, 4800.0))
        self._pitch_phase = 0
        self.voiceprob = 1.0
        self.voicegain = 1.0
        self.click = False
        self.rtf = 0.0
        self.frames = 0
        self._f0 = (0.0, 0.0)
        self._vad = 0.0
        self._band_gain_db = np.zeros(N_BANDS, dtype=np.float64)
        # 32 bands -> 513 bins as one small matmul (np.interp allocates each frame)
        self._band_w = np.empty((self.stft.bins, N_BANDS), dtype=np.float32)
        eye = np.zeros(N_BANDS, dtype=np.float64)
        for j in range(N_BANDS):
            eye.fill(0.0)
            eye[j] = 1.0
            self._band_w[:, j] = np.interp(self.stft.freqs, self.band_centers, eye)
        self.stride = 2          # neural mask + pitch update every other frame
        self._phase = 0
        self._cached_gains = np.ones(N_BANDS, dtype=np.float32)
        self._cached_vad = 0.5
        self.lock = threading.Lock()
        self.profile = None
        self.gate: SpeakerGate | None = None
        if profile_path:
            self.load_profile(profile_path)
        self.saturator = Saturator(fs, self.preset.warmth)
        self.deesser = DeEsser(fs, self.preset.deess)
        self.limiter = SoftLimiter(fs, self.preset.ceiling_db)
        self.cond = FilterChain([])
        self.shelf_low = Biquad.low_shelf(fs, 180.0, self.preset.low_shelf_db)
        self.shelf_high = Biquad.high_shelf(fs, 7000.0, self.preset.air_db)
        self.transient = TransientGate(fs, HOP, self.preset.transient_db,
                                       self.preset.transient_sensitivity)
        self.configure(self.preset)
        self._stats = {
            "in_db": -120.0, "out_db": -120.0, "noise_db": -120.0,
            "gain_db": 0.0, "voice": 0.0, "voice_gain_db": 0.0,
            "presence": 0.0, "click": False, "rtf": 0.0,
            "bands_db": [-120.0] * N_BANDS, "gains_db": [0.0] * N_BANDS,
            "latency_ms": 1000.0 * LATENCY_SAMPLES / self.fs,
            "model_ok": self.model_ok, "frames": 0, "f0": 0.0,
        }

    # ------------------------------------------------------------------
    def _load_model(self):
        if not self.model_path.exists():
            return
        params, meta = StreamingMaskNet.load_file(str(self.model_path))
        self.net = StreamingMaskNet(params)
        self.model_meta = meta
        self.model_ok = True

    def load_profile(self, path: str | Path):
        vp = Voiceprint.load(str(path))
        if vp.fs != self.fs:
            raise ValueError(f"voiceprint is for {vp.fs} Hz, engine runs at {self.fs} Hz")
        self.profile = vp
        with self.lock:
            self.gate = SpeakerGate(vp, self.fs, self.preset.voice_db,
                                    self.preset.voice_strictness)

    def configure(self, preset: Preset):
        """Apply a preset (or edited preset) to every stage."""
        with self.lock:
            self.preset = preset
            filters = [Biquad.highpass(self.fs, preset.hpf_hz, 0.7071),
                       Biquad.highpass(self.fs, preset.hpf_hz, 0.7071)]
            self.cond = FilterChain(filters + hum_chain(self.fs, preset.hum_hz,
                                                        preset.hum_depth_db,
                                                        f_min=1.1 * preset.hpf_hz).filters)
            self.saturator.mix = float(np.clip(preset.warmth, 0.0, 1.0))
            self.deesser.amount = float(np.clip(preset.deess, 0.0, 1.0))
            self.limiter.ceiling = db_to_lin(preset.ceiling_db)
            self.shelf_low = Biquad.low_shelf(self.fs, 180.0, preset.low_shelf_db)
            self.shelf_high = Biquad.high_shelf(self.fs, 7000.0, preset.air_db)
            self.transient.attenuation_db = preset.transient_db
            self.transient.sensitivity = preset.transient_sensitivity
            if self.gate is not None:
                self.gate.floor_lin = db_to_lin(preset.voice_db)
                self.gate.strictness = preset.voice_strictness

    def set_preset(self, name: str):
        if name not in PRESETS:
            raise KeyError(f"unknown preset {name!r}")
        self.configure(PRESETS[name])

    def update(self, **params):
        data = self.preset.to_dict()
        data.update({k: v for k, v in params.items() if k in data})
        self.configure(Preset.from_dict(data))

    def reset(self):
        self.stft.reset()
        self.feats.reset()
        if self.net:
            self.net.reset()
        self.cond.reset()
        self.transient.reset()
        self.saturator.hp.reset()
        self.deesser.bands.reset()
        self.limiter.gain = 1.0
        self.shelf_low.reset()
        self.shelf_high.reset()
        self.dc_state.fill(0.0)
        self.gain_db.fill(0.0)
        self._phase = 0
        self._pitch_phase = 0
        self._cached_gains[:] = 1.0
        self._cached_vad = 0.5
        if self.gate:
            self.gate.reset()

    # ------------------------------------------------------------------
    def process(self, block: np.ndarray) -> np.ndarray:
        # A preset change from the dashboard rebuilds the filters. Hold the
        # lock so the audio callback never sees a half-swapped chain.
        with self.lock:
            return self._process(block)

    def _process(self, block: np.ndarray) -> np.ndarray:
        t0 = time.perf_counter()
        x = np.asarray(block, dtype=np.float32).reshape(-1)
        n = x.size

        # stage 1: DC, rumble, hum
        x = dc_block(x, self.dc_state)
        x = self.cond.process(x)

        # stage 2: spectral frame + features
        spec = self.stft.push(x)
        power = spec.real ** 2 + spec.imag ** 2
        feats, info = self.feats.process(power)

        # stage 3: neural mask (recurrent state steps at half the frame rate;
        # the gain smoothing below bridges the 10.7 ms gap)
        self._phase += 1
        do_net = (self._phase % self.stride) == 1
        if do_net:
            if self.net is not None:
                gains, vad = self.net.step(feats)
            else:
                gains = np.ones(N_BANDS, dtype=np.float32)
                vad = 0.5
            self._cached_gains, self._cached_vad = gains, vad
        else:
            gains, vad = self._cached_gains, self._cached_vad

        # stage 4: click gate
        t_gain, clicked = self.transient.process(self.stft.freqs, power,
                                                 info["flatness"])

        # stage 5: same-voice gate (pitch every 3rd frame; it changes slowly)
        if self.gate is not None and self.preset.voice_enabled:
            self._pitch_phase += 1
            if (self._pitch_phase % 3) == 1:
                self._f0 = estimate_f0(self.stft.buf, self.fs)
            v_gain, v_prob = self.gate.process(info["log_bands"], self._f0[0],
                                               self._f0[1], vad)
        else:
            v_gain, v_prob = 1.0, 1.0

        # gains in dB, depth scaled by the preset
        g_db = 20.0 * np.log10(np.maximum(gains, 1e-3))
        depth = abs(self.preset.denoise_db) / 26.0
        g_db = np.clip(g_db * depth * self.preset.denoise_mix,
                       self.preset.denoise_db, 0.0)
        self._band_gain_db = g_db

        # interpolate bands to FFT bins, then smooth in dB
        g_bin_db = self._band_w @ g_db
        target_sm = np.where(g_bin_db < self.gain_db, 0.55, 0.22)
        g_bin_db -= self.gain_db
        g_bin_db *= target_sm
        self.gain_db += g_bin_db

        mask = np.exp(self.gain_db * 0.11512925464970229)
        mask *= t_gain * v_gain
        spec *= mask
        y = self.stft.synthesize(spec)

        # stage 6: warmth + safety
        y = self.shelf_low.process(y)
        y = self.saturator.process(y)
        y = self.shelf_high.process(y)
        top = info["bands"][self._deess_lo:]
        sib = math.sqrt(float(top.sum()) / max(1, top.size))
        y = self.deesser.process(y, sib)
        y = self.limiter.process(y)
        y = np.nan_to_num(y, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

        # diagnostics
        dt = time.perf_counter() - t0
        self.rtf += 0.05 * ((dt / (n / self.fs)) - self.rtf)
        self.frames += 1
        self.voicegain = v_gain
        self.voiceprob = v_prob
        self.click = clicked
        self._vad = float(vad)
        # The dashboard polls at 6.7 Hz; a fresh meter every 4 frames (47 Hz)
        # is invisible to the eye and keeps list building off the hot path.
        if self.frames % 4 == 0:
            self._stats = {
                "in_db": float(20 * math.log10(math.sqrt(float(np.mean(x * x))) + 1e-9)),
                "out_db": float(20 * math.log10(math.sqrt(float(np.mean(y * y))) + 1e-9)),
                "noise_db": float(10 * math.log10(float(info["noise_pow"].sum())
                                                * self._power_scale + 1e-18)),
                "gain_db": float(20 * math.log10(float(np.mean(mask)) + 1e-9)),
                "voice": v_prob,
                "voice_gain_db": float(20 * math.log10(v_gain + 1e-9)),
                "presence": float(vad),
                "click": clicked,
                "rtf": self.rtf,
                "bands_db": (10.0 * np.log10(info["bands"] + 1e-12)).tolist(),
                "gains_db": self._band_gain_db.tolist(),
                "latency_ms": 1000.0 * LATENCY_SAMPLES / self.fs,
                "model_ok": self.model_ok,
                "frames": self.frames,
                "f0": self._f0[0],
            }
        return y

    def stats(self) -> dict:
        return dict(self._stats)

    # ------------------------------------------------------------------
    def process_offline(self, audio: np.ndarray) -> np.ndarray:
        """Process a whole file, compensate the 768-sample chain delay."""
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        self.reset()
        total = int(np.ceil(audio.size / HOP) * HOP) + FFT_SIZE
        padded = np.zeros(total, dtype=np.float32)
        padded[:audio.size] = audio
        out = np.empty(total, dtype=np.float32)
        for i in range(0, total, HOP):
            out[i:i + HOP] = self.process(padded[i:i + HOP])
        # output[n] is input[n - latency]: drop the head, keep exactly n samples
        return out[LATENCY_SAMPLES:LATENCY_SAMPLES + audio.size].copy()

    def enroll(self, audio: np.ndarray) -> Voiceprint:
        """Learn the speaker from a recording, using the live input chain.

        The voiceprint must see the same rumble/hum filtering as live audio,
        otherwise its band shape is biased and the gate ducks its own speaker.
        """
        from .voiceprint import build_voiceprint, calibrate_voiceprint
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        state = np.zeros(1, dtype=np.float32)
        conditioned = self.cond.process(dc_block(audio, state))
        vp = build_voiceprint(conditioned, self.fs, name="me")
        vp = calibrate_voiceprint(vp, conditioned, self.fs)
        self.profile = vp
        with self.lock:
            self.gate = SpeakerGate(vp, self.fs, self.preset.voice_db,
                                    self.preset.voice_strictness)
        return vp
