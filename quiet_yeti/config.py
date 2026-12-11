"""Shared constants and presets."""

from dataclasses import dataclass, asdict

SAMPLE_RATE = 48000
BLOCK = 256          # samples per audio callback block (5.33 ms)
FFT_SIZE = 1024      # analysis window (21.3 ms)
HOP = 256            # 75% overlap
N_BANDS = 32         # ERB bands used by the neural denoiser

# A Hann frame contributes nothing to its first sample, so the chain delays
# the signal by FFT_SIZE - HOP samples (16 ms at 48 kHz).
LATENCY_SAMPLES = FFT_SIZE - HOP


@dataclass
class Preset:
    """User-facing knobs. All gains are in dB."""

    name: str = "podcast"
    # Stage 1: conditioning
    hpf_hz: float = 90.0            # kills desk rumble and handling noise
    hum_hz: float = 60.0            # mains hum and harmonics (50 in EU)
    hum_depth_db: float = -24.0
    # Stage 2: click / tap suppression
    transient_db: float = -22.0
    transient_sensitivity: float = 1.0
    # Stage 3: neural denoiser
    denoise_db: float = -26.0
    denoise_mix: float = 1.0
    # Stage 4: same-voice gate
    voice_db: float = -28.0
    voice_strictness: float = 0.5   # 0 = loose, 1 = strict
    voice_enabled: bool = True
    # Stage 5: warmth
    warmth: float = 0.35            # harmonic saturation mix 0..1
    low_shelf_db: float = 1.8       # 180 Hz warmth
    air_db: float = 1.2             # 7 kHz presence
    deess: float = 0.45             # 5-9 kHz tamer
    # Output
    ceiling_db: float = -1.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Preset":
        allowed = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in allowed})


PRESETS = {
    # Voice-first, natural tone.
    "natural": Preset(
        name="natural",
        denoise_db=-24.0,
        transient_db=-20.0,
        voice_db=-24.0,
        warmth=0.20,
        low_shelf_db=1.0,
        air_db=0.8,
        deess=0.35,
    ),
    # Speech content: strong cleanup, fuller low end.
    "podcast": Preset(name="podcast"),
    # Live streaming: stronger click removal and isolation.
    "stream": Preset(
        name="stream",
        denoise_db=-30.0,
        transient_db=-26.0,
        transient_sensitivity=1.25,
        voice_db=-32.0,
        voice_strictness=0.6,
        warmth=0.45,
        low_shelf_db=2.2,
        air_db=1.6,
        deess=0.55,
    ),
    # Music / singing: keep the full signal, no speaker gate.
    "music": Preset(
        name="music",
        hpf_hz=45.0,
        hum_hz=0.0,
        denoise_db=-12.0,
        transient_db=-10.0,
        voice_enabled=False,
        warmth=0.30,
        low_shelf_db=0.8,
        air_db=1.0,
        deess=0.25,
    ),
}
