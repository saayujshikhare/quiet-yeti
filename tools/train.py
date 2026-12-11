"""Train the GRU mask estimator on prepared frame data."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from quiet_yeti.model import TorchMaskNet  # noqa: E402


def batch_from(npz, rng, batch: int, seq: int):
    x_all, y_all, v_all = npz["X"], npz["gains"], npz["vad"]
    lengths = npz["lengths"]
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    xs = np.empty((batch, seq, x_all.shape[1]), np.float32)
    ys = np.empty((batch, seq, y_all.shape[1]), np.float32)
    vs = np.empty((batch, seq), np.float32)
    for b in range(batch):
        clip = int(rng.integers(0, lengths.size))
        start = offsets[clip]
        n = int(lengths[clip])
        take = min(seq, n)
        pos = int(rng.integers(0, max(1, n - take + 1)))
        xs[b, :take] = x_all[start + pos:start + pos + take]
        ys[b, :take] = y_all[start + pos:start + pos + take]
        vs[b, :take] = v_all[start + pos:start + pos + take]
        if take < seq:
            xs[b, take:] = xs[b, take - 1]
            ys[b, take:] = ys[b, take - 1]
            vs[b, take:] = vs[b, take - 1]
    return xs, ys, vs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/tmp/quiet_yeti/train.npz")
    ap.add_argument("--val", default="/tmp/quiet_yeti/val.npz")
    ap.add_argument("--out", default=str(ROOT / "models" / "quiet_yeti.npz"))
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--steps-per-epoch", type=int, default=150)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=192)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--hidden", type=int, default=64)
    args = ap.parse_args()

    import torch
    from torch.nn import functional as F

    torch.set_num_threads(args.threads)
    torch.manual_seed(1234)
    rng = np.random.default_rng(1234)

    train = np.load(args.data)
    val = np.load(args.val)
    print(f"train frames {train['X'].shape[0]}, val frames {val['X'].shape[0]}")

    net = TorchMaskNet.build(hidden=args.hidden)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"parameters: {n_params}")
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=1e-5)
    total_steps = args.epochs * args.steps_per_epoch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total_steps,
                                                       eta_min=args.lr * 0.08)

    def evaluate():
        net.eval()
        losses = []
        with torch.no_grad():
            for _ in range(12):
                x, yg, yv = batch_from(val, rng, args.batch, args.seq)
                x, yg, yv = (torch.from_numpy(a) for a in (x, yg, yv))
                pg, pv = net(x)
                w = 0.35 + 1.65 * yv.unsqueeze(-1)
                loss = (w * (pg - yg) ** 2).mean()
                loss = loss + 0.08 * F.binary_cross_entropy_with_logits(pv, yv)
                losses.append(float(loss))
        net.train()
        return float(np.mean(losses))

    best = math.inf
    t_start = time.time()
    step = 0
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        t0 = time.time()
        running = []
        for _ in range(args.steps_per_epoch):
            x, yg, yv = batch_from(train, rng, args.batch, args.seq)
            x, yg, yv = (torch.from_numpy(a) for a in (x, yg, yv))
            pg, pv = net(x)
            w = 0.35 + 1.65 * yv.unsqueeze(-1)
            loss_mask = (w * (pg - yg) ** 2).mean()
            loss_vad = F.binary_cross_entropy_with_logits(pv, yv)
            smooth = torch.diff(pg, dim=-1).abs().mean()
            loss = loss_mask + 0.08 * loss_vad + 0.01 * smooth
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            running.append(float(loss.detach()))
            if step % 50 == 0:
                print(f"  {step}/{total_steps} loss {np.mean(running[-50:]):.4f}", flush=True)
        v = evaluate()
        print(f"epoch {epoch + 1}/{args.epochs}  train {np.mean(running):.4f}  "
              f"val {v:.4f}  {time.time() - t0:.0f}s", flush=True)
        if v < best:
            best = v
            meta = {
                "architecture": f"GRU-{args.hidden}x2 + layernorm + 32 band mask head",
                "params": n_params,
                "hidden": args.hidden,
                "n_bands": 32,
                "n_fft": 1024,
                "hop": 256,
                "sample_rate": 48000,
                "feature_span_hz": 8000.0,
                "val_loss": round(best, 5),
                "epochs": args.epochs,
                "steps": step,
                "trained_on": "LibriSpeech dev-clean + synthetic Yeti-like noise",
                "date": time.strftime("%Y-%m-%d"),
            }
            TorchMaskNet.export(net, str(out_path), meta)
            print(f"  saved {out_path} (val {best:.4f})", flush=True)
    print(f"done in {(time.time() - t_start) / 60:.1f} min, best val {best:.4f}")
    summary = {"best_val": best, "steps": step, "params": n_params,
               "minutes": round((time.time() - t_start) / 60, 1), "model": str(out_path)}
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "train_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
