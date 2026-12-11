"""Build frame-level training data from LibriSpeech + synthetic noise.

Each example is a 3 s mixture of clean speech and a noise scene. Features and
mask targets come from quiet_yeti.frames, the same code the engine uses.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from quiet_yeti.config import SAMPLE_RATE  # noqa: E402
from quiet_yeti.frames import analyze  # noqa: E402
import noisegen as ng  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def resample_to_48k(audio: np.ndarray, rate: int) -> np.ndarray:
    if rate == 48000:
        return audio.astype(np.float32)
    g = np.gcd(rate, 48000)
    return resample_poly(audio, 48000 // g, rate // g).astype(np.float32)


def load_clip(path: Path, seconds: float, rng: np.random.Generator) -> np.ndarray:
    audio, rate = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32)
    audio = audio - float(np.mean(audio))
    need = int(seconds * rate)
    if audio.size > need:
        start = int(rng.integers(0, audio.size - need))
        audio = audio[start:start + need]
    else:
        audio = np.pad(audio, (0, need - audio.size))
    audio = resample_to_48k(audio, rate)
    peak = float(np.max(np.abs(audio)))
    if peak > 1e-6:
        audio = audio / peak * 0.35
    return audio[: int(seconds * 48000)]


def load_noise_file(path: Path, n: int, rng: np.random.Generator) -> np.ndarray:
    """Random crop of a real room/mic recording, looped to length n."""
    audio, rate = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = resample_to_48k(audio.astype(np.float32), rate)
    if audio.size < n:
        reps = int(np.ceil(n / max(audio.size, 1)))
        audio = np.tile(audio, reps)
    start = int(rng.integers(0, max(1, audio.size - n)))
    noise = audio[start:start + n]
    noise = noise - float(np.mean(noise))
    return noise.astype(np.float32)


def make_noise(clean: np.ndarray, rng: np.random.Generator,
               others: list[Path], babble_p: float = 0.18,
               noise_pool: list[Path] | None = None):
    fs = 48000
    if noise_pool and rng.random() < 0.5:
        path = noise_pool[int(rng.integers(0, len(noise_pool)))]
        noise = load_noise_file(path, clean.size, rng)
        if rng.random() < 0.5:
            noise = noise + 0.3 * ng.random_noise(clean.size, fs, rng)
        return noise.astype(np.float32)
    noise = ng.random_noise(clean.size, fs, rng)
    if rng.random() < babble_p and others:
        n_talkers = int(rng.integers(2, 4))
        babble = np.zeros(clean.size, dtype=np.float32)
        for _ in range(n_talkers):
            path = others[int(rng.integers(0, len(others)))]
            other = load_clip(path, clean.size / fs, rng)
            gain = rng.uniform(0.12, 0.35)
            babble += other * gain
        noise = noise * 0.55 + babble
    return noise.astype(np.float32)


def collect(libri: Path, out_dir: Path, clips: int, val_clips: int,
            seconds: float, seed: int, val_speakers: list[str],
            noise_pool: list[Path] | None = None):
    rng = np.random.default_rng(seed)
    by_speaker: dict[str, list[Path]] = {}
    for path in sorted(libri.rglob("*.flac")):
        by_speaker.setdefault(path.parent.parent.name, []).append(path)
    speakers = sorted(by_speaker)
    val_set = [s for s in val_speakers if s in by_speaker]
    if not val_set:
        val_set = speakers[-4:]
    train_set = [s for s in speakers if s not in val_set]
    print(f"speakers: {len(train_set)} train / {len(val_set)} val")

    def build_split(names, count, tag):
        xs, ys, vs, lengths = [], [], [], []
        audio_pairs = []
        t0 = time.time()
        for i in range(count):
            spk = names[int(rng.integers(0, len(names)))]
            files = by_speaker[spk]
            path = files[int(rng.integers(0, len(files)))]
            clean = load_clip(path, seconds, rng)
            others = []
            for _ in range(2):
                spk2 = names[int(rng.integers(0, len(names)))]
                f2 = by_speaker[spk2]
                others.append(f2[int(rng.integers(0, len(f2)))])
            noise = make_noise(clean, rng, others, noise_pool=noise_pool)
            snr_db = float(rng.uniform(-3.0, 16.0))
            noise = noise * (np.sqrt(np.mean(clean ** 2) + 1e-12)
                             / (np.sqrt(np.mean(noise ** 2) + 1e-12)
                                * 10 ** (snr_db / 20.0) + 1e-12))
            mixed = clean + noise
            peak = float(np.max(np.abs(mixed)))
            if peak > 0.99:
                mixed = mixed / peak * 0.98
                clean = clean / peak * 0.98
                noise = noise / peak * 0.98
            data = analyze(clean, noise, 48000)
            xs.append(data["X"])
            ys.append(data["gains"])
            vs.append(data["vad"])
            lengths.append(data["X"].shape[0])
            if tag == "val" and i < 24:
                audio_pairs.append((clean.copy(), mixed.copy()))
            if (i + 1) % 100 == 0:
                print(f"  {tag} {i + 1}/{count}  {time.time() - t0:.0f}s", flush=True)
        np.savez(out_dir / f"{tag}.npz",
                 X=np.concatenate(xs), gains=np.concatenate(ys),
                 vad=np.concatenate(vs), lengths=np.asarray(lengths, np.int32))
        if audio_pairs:
            np.savez(out_dir / "val_audio.npz",
                     clean=np.stack([p[0] for p in audio_pairs]),
                     noisy=np.stack([p[1] for p in audio_pairs]))
        print(f"{tag}: {sum(lengths)} frames from {count} clips")

    build_split(train_set, clips, "train")
    build_split(val_set, val_clips, "val")
    meta = {
        "speakers_train": len(train_set), "speakers_val": len(val_set),
        "val_speakers": val_set, "clip_seconds": seconds, "sample_rate": 48000,
        "clips_train": clips, "clips_val": val_clips,
        "noise": "synthetic: hiss, room, fan, pink, hum, keys, knocks, babble",
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--libri", default="/tmp/data/libri/LibriSpeech/dev-clean")
    ap.add_argument("--out", default="/tmp/quiet_yeti")
    ap.add_argument("--clips", type=int, default=1300)
    ap.add_argument("--val-clips", type=int, default=70)
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--noise-dir", default=None,
                    help="folder of recorded room noise (wav/flac) to mix in")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    val_speakers = []
    spk_file = ROOT / "assets" / "speakers.txt"
    if spk_file.exists():
        val_speakers = [s.strip() for s in spk_file.read_text().split() if s.strip()]
    noise_pool = []
    if args.noise_dir:
        base = Path(args.noise_dir)
        noise_pool = sorted([p for p in base.rglob("*") if p.suffix.lower() in (
            ".wav", ".flac", ".ogg")])
        print(f"recorded noise files: {len(noise_pool)}")
    collect(Path(args.libri), out, args.clips, args.val_clips, args.seconds,
            args.seed, val_speakers, noise_pool)


if __name__ == "__main__":
    main()
