"""Fit the background speaker model used by the same-voice gate.

Diagonal statistics of ERB band shapes over many LibriSpeech speakers. The
gate compares the enrolled speaker against this background, so the score means
"more like me than like an average stranger". Output is ~2 kB.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from quiet_yeti.config import HOP, SAMPLE_RATE  # noqa: E402
from quiet_yeti.features import FeatureExtractor  # noqa: E402
from quiet_yeti.stft import StreamingSTFT  # noqa: E402
from quiet_yeti.voiceprint import estimate_f0  # noqa: E402


def collect_shapes(audio: np.ndarray) -> np.ndarray:
    stft = StreamingSTFT()
    feats = FeatureExtractor()
    total = int(np.ceil(audio.size / HOP) * HOP)
    padded = np.zeros(total, np.float32)
    padded[:audio.size] = audio
    rows = []
    alpha = np.exp(-(HOP / SAMPLE_RATE) / 0.25)
    cur = None
    for start in range(0, total, HOP):
        spec = stft.push(padded[start:start + HOP])
        _, info = feats.process(spec.real ** 2 + spec.imag ** 2)
        f0, strength = estimate_f0(stft.buf)
        logb = info["log_bands"]
        cur = logb.copy() if cur is None else alpha * cur + (1 - alpha) * logb
        if strength > 0.4 and f0 > 0 and info["flatness"] < 0.45:
            rows.append(cur - cur.mean())
    return np.stack(rows) if rows else np.zeros((0, 32), np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--libri", default="/tmp/data/libri/LibriSpeech/dev-clean")
    ap.add_argument("--out", default=str(ROOT / "models" / "voice_background.npz"))
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--max-speakers", type=int, default=40)
    args = ap.parse_args()
    base = Path(args.libri)
    speakers = sorted([p for p in base.iterdir() if p.is_dir()])[:args.max_speakers]
    all_rows = []
    for spk in speakers:
        files = sorted(spk.glob("*/*.flac"))[:12]
        chunks, total = [], 0
        for f in files:
            audio, rate = sf.read(str(f), dtype="float32", always_2d=False)
            g = np.gcd(rate, SAMPLE_RATE)
            audio = resample_poly(audio, SAMPLE_RATE // g, rate // g).astype(np.float32)
            audio -= float(audio.mean())
            audio /= float(np.max(np.abs(audio)) + 1e-9)
            audio *= 0.5
            chunks += [audio, np.zeros(int(0.25 * SAMPLE_RATE), np.float32)]
            total += audio.size
            if total > args.seconds * SAMPLE_RATE:
                break
        if not chunks:
            continue
        rows = collect_shapes(np.concatenate(chunks)[:int(args.seconds * SAMPLE_RATE)])
        if rows.shape[0] > 40:
            all_rows.append(rows)
    data = np.concatenate(all_rows)
    mu = data.mean(axis=0)
    sd = np.maximum(data.std(axis=0), 0.5)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, mu=mu, sd=sd, speakers=len(all_rows), frames=len(data))
    print(f"wrote {out}: {len(data)} frames from {len(all_rows)} speakers, "
          f"sd {sd.min():.2f}..{sd.max():.2f}")


if __name__ == "__main__":
    main()
