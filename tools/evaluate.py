"""Measure the trained chain on held-out speakers and noise.

SI-SDR is reported against an EQ-matched reference (the clean speech passed
through the same warmth and rumble chain with the mask off), because the
intentional low-cut and tone shaping rotate phase and would otherwise dominate
the score. STOI and noise-only attenuation are also reported.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from quiet_yeti.config import HOP, SAMPLE_RATE  # noqa: E402
from quiet_yeti.engine import Engine  # noqa: E402
from quiet_yeti import bench  # noqa: E402
from metrics import si_sdr, stoi_score, band_db  # noqa: E402


def frame_rms(x: np.ndarray, hop: int = HOP) -> np.ndarray:
    n = (x.size // hop) * hop
    return np.sqrt(np.mean(x[:n].reshape(-1, hop) ** 2, axis=1) + 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", default="/tmp/quiet_yeti/val_audio.npz")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--preset", default="podcast")
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default=str(ROOT / "reports" / "eval.json"))
    args = ap.parse_args()
    data = np.load(args.audio)
    clean, noisy = data["clean"], data["noisy"]
    engine = Engine(preset=args.preset, profile_path=args.profile,
                    model_path=args.model)
    if not engine.model_ok:
        raise SystemExit("no model loaded: train first")
    ref_engine = Engine(preset=args.preset, model_path=args.model)
    ref_engine.net = None                    # same EQ and warmth, no mask
    ref_engine.transient.attenuation_db = 0.0  # do not clip the reference

    rows = []
    t0 = time.time()
    for i in range(clean.shape[0]):
        c, nz = clean[i], noisy[i]
        out = engine.process_offline(nz)
        ref = ref_engine.process_offline(c)
        n = min(c.size, nz.size, out.size, ref.size)
        c, nz, out, ref = c[:n], nz[:n], out[:n], ref[:n]

        # noise-only and speech-only regions, judged from the known components
        rc, rn = frame_rms(c), frame_rms(nz - c)
        m = min(rc.size, rn.size)
        rc, rn = rc[:m], rn[:m]
        go, gn = frame_rms(out), frame_rms(nz)
        go, gn = go[:m], gn[:m]
        noise_mask = rn > 3.0 * rc
        speech_mask = rc > 2.0 * rn
        noise_cut = (20 * np.log10(np.mean(go[noise_mask] ** 2) + 1e-18)
                     - 20 * np.log10(np.mean(gn[noise_mask] ** 2) + 1e-18)) \
            if noise_mask.sum() > 10 else np.nan
        speech_keep = (20 * np.log10(np.mean(go[speech_mask] ** 2) + 1e-18)
                       - 20 * np.log10(np.mean(gn[speech_mask] ** 2) + 1e-18)) \
            if speech_mask.sum() > 10 else np.nan

        rows.append({
            "si_sdr_in": si_sdr(ref, nz),
            "si_sdr_out": si_sdr(ref, out),
            "stoi_in": stoi_score(c, nz),
            "stoi_out": stoi_score(c, out),
            "noise_cut": noise_cut,
            "speech_keep": speech_keep,
            "level_in": band_db(nz),
            "level_out": band_db(out),
        })
    elapsed = time.time() - t0

    def mean(key):
        vals = [r[key] for r in rows if np.isfinite(r[key])]
        return float(np.mean(vals)) if vals else float("nan")

    summary = {
        "clips": len(rows),
        "si_sdr_in_db": round(mean("si_sdr_in"), 2),
        "si_sdr_out_db": round(mean("si_sdr_out"), 2),
        "si_sdr_gain_db": round(mean("si_sdr_out") - mean("si_sdr_in"), 2),
        "stoi_in": round(mean("stoi_in"), 4),
        "stoi_out": round(mean("stoi_out"), 4),
        "noise_only_attenuation_db": round(mean("noise_cut"), 1),
        "speech_level_change_db": round(mean("speech_keep"), 1),
        "level_change_db": round(mean("level_out") - mean("level_in"), 2),
        "offline_rtf": round(elapsed / (len(rows) * 3.0), 4),
        "note": ("SI-SDR is measured against the tone-shaped clean reference; "
                 "STOI and noise attenuation are against the dry signals."),
    }
    summary["model"] = str(engine.model_path)
    summary["bench"] = bench.run_bench(Engine(preset=args.preset,
                                              model_path=args.model), seconds=15.0)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
