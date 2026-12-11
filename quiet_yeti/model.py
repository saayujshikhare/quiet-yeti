"""The neural denoiser: a two-layer GRU mask estimator.

Training uses PyTorch (tools/train.py). Live inference uses a hand written
NumPy forward pass with the same weights, which keeps the real-time cost at a
few percent of one core and removes any framework dependency at run time.

Outputs per frame:
  gains  (32,)  band mask in [floor, 1]
  voice  (1,)   speech presence logit
"""

import math

import numpy as np
from scipy.special import expit

from .features import N_FEATURES

N_BANDS = 32
HIDDEN = 64
MASK_FLOOR = 0.02


class StreamingMaskNet:
    """NumPy GRU that matches torch.nn.GRU exactly."""

    def __init__(self, params: dict, n_in: int = N_FEATURES, hidden: int | None = None,
                 n_bands: int = N_BANDS):
        # infer sizes from the checkpoint so a retrained model always loads
        hidden = hidden or int(params["gru0.weight_hh"].shape[1])
        n_in = int(params["gru0.weight_ih"].shape[1])
        n_bands = int(params["gain.weight"].shape[0])
        self.n_in = n_in
        self.hidden = hidden
        self.n_bands = n_bands
        self.load(params)

    def load(self, params: dict):
        # weights are stored as float32 (3H, in) and (3H, H); biases are fused
        self.w_ih0 = np.ascontiguousarray(params["gru0.weight_ih"].astype(np.float32))
        self.w_hh0 = np.ascontiguousarray(params["gru0.weight_hh"].astype(np.float32))
        self.bih0 = np.ascontiguousarray(params["gru0.bias_ih"].astype(np.float32))
        self.bhh0 = np.ascontiguousarray(params["gru0.bias_hh"].astype(np.float32))
        self.w_ih1 = np.ascontiguousarray(params["gru1.weight_ih"].astype(np.float32))
        self.w_hh1 = np.ascontiguousarray(params["gru1.weight_hh"].astype(np.float32))
        self.bih1 = np.ascontiguousarray(params["gru1.bias_ih"].astype(np.float32))
        self.bhh1 = np.ascontiguousarray(params["gru1.bias_hh"].astype(np.float32))
        self.ln_w = np.asarray(params["norm.weight"], dtype=np.float32)
        self.ln_b = np.asarray(params["norm.bias"], dtype=np.float32)
        self.gain_w = np.asarray(params["gain.weight"], dtype=np.float32)  # (bands, H)
        self.gain_b = np.asarray(params["gain.bias"], dtype=np.float32)    # (bands,)
        self.vad_w = np.asarray(params["vad.weight"], dtype=np.float32).ravel()  # (H,)
        self.vad_b = float(np.asarray(params["vad.bias"]).ravel()[0])
        self.ln_eps = float(params.get("ln_eps", 1e-5))
        # scratch buffers: one block of work per frame, zero allocations
        self._buf = {k: np.empty(3 * self.hidden, dtype=np.float32)
                     for k in ("gx", "gh")}
        for k in ("r", "z", "n", "t"):
            self._buf[k] = np.empty(self.hidden, dtype=np.float32)
        self.reset()

    def reset(self):
        self.h0 = np.zeros(self.hidden, dtype=np.float32)
        self.h1 = np.zeros(self.hidden, dtype=np.float32)

    def _cell(self, x, h, w_ih, w_hh, b_ih, b_hh):
        """PyTorch GUR semantics, in place: (1-z)*n + z*h.

        All arithmetic reuses scratch arrays, so one cell makes no allocations.
        """
        b = self._buf
        gx, gh = b["gx"], b["gh"]
        np.dot(w_ih, x, out=gx)
        np.dot(w_hh, h, out=gh)
        gx += b_ih
        gh += b_hh
        dim = h.size
        r, z, n = b["r"], b["z"], b["n"]
        np.add(gx[:dim], gh[:dim], out=r)
        expit(r, out=r)
        np.add(gx[dim:2 * dim], gh[dim:2 * dim], out=z)
        expit(z, out=z)
        gh_n = gh[2 * dim:]
        gh_n *= r
        gh_n += gx[2 * dim:]
        np.tanh(gh_n, out=n)
        t = b["t"]
        np.subtract(1.0, z, out=t)
        t *= n
        z *= h
        t += z
        h[:] = t
        return h

    def step(self, feats: np.ndarray) -> tuple[np.ndarray, float]:
        """One frame in, band gains and a speech probability out."""
        feats = np.asarray(feats, dtype=np.float32)
        self.h0 = self._cell(feats, self.h0, self.w_ih0, self.w_hh0,
                             self.bih0, self.bhh0)
        self.h1 = self._cell(self.h0, self.h1, self.w_ih1, self.w_hh1,
                             self.bih1, self.bhh1)
        mean = float(self.h1.mean())
        var = float(self.h1.var())
        y = (self.h1 - mean) / math.sqrt(var + self.ln_eps)
        y = y * self.ln_w + self.ln_b
        raw = self.gain_w @ y + self.gain_b
        gains = MASK_FLOOR + (1.0 - MASK_FLOOR) * expit(raw)
        vad = float(expit(float(self.vad_w @ y) + self.vad_b))
        return gains.astype(np.float32, copy=False), vad

    # --- persistence ---------------------------------------------------
    @staticmethod
    def save(path: str, params: dict, meta: dict | None = None):
        payload = {k: np.asarray(v) for k, v in params.items()}
        if meta:
            for k, v in meta.items():
                payload["meta_" + k] = np.asarray(v)
        np.savez_compressed(path, **payload)

    @staticmethod
    def load_file(path: str) -> tuple[dict, dict]:
        data = np.load(path, allow_pickle=False)
        params, meta = {}, {}
        for key in data.files:
            if key.startswith("meta_"):
                meta[key[5:]] = data[key].item() if data[key].ndim == 0 else data[key]
            else:
                params[key] = data[key]
        return params, meta


class TorchMaskNet:
    """Same model in PyTorch, used only for training."""

    @staticmethod
    def build(n_in: int = N_FEATURES, hidden: int = HIDDEN, n_bands: int = N_BANDS):
        import torch
        from torch import nn

        class _Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.gru0 = nn.GRU(n_in, hidden, batch_first=True)
                self.gru1 = nn.GRU(hidden, hidden, batch_first=True)
                self.norm = nn.LayerNorm(hidden)
                self.gain = nn.Linear(hidden, n_bands)
                self.vad = nn.Linear(hidden, 1)
                self.drop = nn.Dropout(0.05)
                self.floor = MASK_FLOOR

            def forward(self, x):
                h0, _ = self.gru0(x)
                h0 = self.drop(h0)
                h1, _ = self.gru1(h0)
                y = self.norm(h1)
                gains = self.floor + (1.0 - self.floor) * torch.sigmoid(self.gain(y))
                vad = self.vad(y).squeeze(-1)
                return gains, vad

        return _Net()

    @staticmethod
    def export(net, path: str, meta: dict):
        """Map torch GRU names to the canonical names used at run time."""
        raw = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
        params = {}
        for layer in ("gru0", "gru1"):
            for part in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
                params[f"{layer}.{part}"] = raw[f"{layer}.{part}_l0"]
        for key in ("norm.weight", "norm.bias", "gain.weight", "gain.bias",
                    "vad.weight", "vad.bias"):
            params[key] = raw[key]
        StreamingMaskNet.save(path, params, meta)
