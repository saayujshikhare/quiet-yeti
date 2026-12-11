"""Build two short demo voices (target + intruder) from LibriSpeech dev-clean."""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent


def utterance_files(libri: Path) -> dict[str, list[Path]]:
    by_speaker: dict[str, list[Path]] = {}
    for path in sorted(libri.rglob("*.flac")):
        by_speaker.setdefault(path.parent.parent.name, []).append(path)
    return by_speaker


def build(files: list[Path], seconds: float, gap: float = 0.35) -> np.ndarray:
    chunks = []
    total = 0
    for path in files:
        audio, rate = sf.read(str(path), dtype="float32", always_2d=False)
        if rate != 48000:
            g = np.gcd(rate, 48000)
            audio = resample_poly(audio, 48000 // g, rate // g).astype(np.float32)
        audio = audio - float(np.mean(audio))
        peak = float(np.max(np.abs(audio)))
        if peak > 1e-6:
            audio = audio / peak * 0.5
        chunks.append(audio)
        chunks.append(np.zeros(int(gap * 48000), dtype=np.float32))
        total += audio.size + int(gap * 48000)
        if total > seconds * 48000:
            break
    out = np.concatenate(chunks)
    return out[: int(seconds * 48000)].astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--libri", default="/tmp/data/libri/LibriSpeech/dev-clean")
    ap.add_argument("--out", default=str(ROOT / "assets"))
    args = ap.parse_args()
    by_speaker = utterance_files(Path(args.libri))
    ranked = sorted(by_speaker.items(), key=lambda kv: -len(kv[1]))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    chosen = []
    for name, files in ranked[:2]:
        target = out / ("demo_speech.wav" if not chosen else "demo_intruder.wav")
        audio = build(files, 22.0 if not chosen else 14.0)
        sf.write(str(target), np.clip(audio, -1, 1), 48000, subtype="PCM_16")
        print(f"{target.name}: speaker {name}, {audio.size / 48000:.1f} s")
        chosen.append(name)
    (out / "ATTRIBUTION.txt").write_text(
        "Demo voices: LibriSpeech dev-clean (Panayotov et al., 2015), "
        "CC BY 4.0. Speakers " + ", ".join(chosen) + ".\n", encoding="utf-8")
    (out / "speakers.txt").write_text("\n".join(chosen) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
