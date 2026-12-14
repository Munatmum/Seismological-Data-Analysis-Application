"""
Pure-NumPy forward pass of the source-parameter CNN.

Inference needs only NumPy, so the application runs the trained network on any
machine, with or without PyTorch.  Training (train_cnn.py) needs PyTorch and
exports its weights to an ``.npz`` that this module reads.  A test checks that
the two forward passes agree to float32 precision.

Architecture (identical in train_cnn.py):

    input (2, 128)                      normalised log10 Omega(f) + mask
    conv1d 2->32,  k=7, same  + ReLU  -> maxpool 2   (32, 64)
    conv1d 32->64, k=5, same  + ReLU  -> maxpool 2   (64, 32)
    conv1d 64->64, k=5, same  + ReLU  -> maxpool 2   (64, 16)
    flatten 1024 -> dense 128 + ReLU -> dense 6
    output: mean of [log10 Omega0 - ref, log10 fc, t*] and their log-variances
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

CONV_LAYERS = [(2, 32, 7), (32, 64, 5), (64, 64, 5)]
DENSE_HIDDEN = 128
N_OUT = 3


def _conv1d_same(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """x (B, Cin, L), w (Cout, Cin, K), b (Cout,) -> (B, Cout, L), zero 'same' padding."""
    B, Cin, L = x.shape
    Cout, _, K = w.shape
    p = K // 2
    xp = np.pad(x, ((0, 0), (0, 0), (p, p)))
    # im2col: (B, Cin, L, K)
    cols = np.lib.stride_tricks.sliding_window_view(xp, K, axis=2)
    out = np.einsum("bclk,ock->bol", cols, w, optimize=True)
    return out + b[None, :, None]


def _maxpool2(x: np.ndarray) -> np.ndarray:
    B, C, L = x.shape
    return x[:, :, : L - L % 2].reshape(B, C, L // 2, 2).max(axis=3)


def forward(params: Dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    """Run one network. x (B, 2, 128) float32 -> (B, 6)."""
    h = np.asarray(x, dtype=np.float32)
    for i in range(len(CONV_LAYERS)):
        h = _conv1d_same(h, params[f"conv{i}.weight"], params[f"conv{i}.bias"])
        h = _maxpool2(np.maximum(h, 0.0))
    h = h.reshape(h.shape[0], -1)
    h = np.maximum(h @ params["fc1.weight"].T + params["fc1.bias"], 0.0)
    return h @ params["fc2.weight"].T + params["fc2.bias"]


def load_ensemble(path: str) -> List[Dict[str, np.ndarray]]:
    """Read every member ``m<k>/<param>`` from one npz file."""
    z = np.load(path, allow_pickle=False)
    members: Dict[int, Dict[str, np.ndarray]] = {}
    for key in z.files:
        if not key.startswith("m"):
            continue
        k, name = key[1:].split("/", 1)
        members.setdefault(int(k), {})[name] = z[key].astype(np.float32)
    return [members[k] for k in sorted(members)]


def predict_ensemble(members, x: np.ndarray, y_mean: np.ndarray, y_std: np.ndarray):
    """
    Deep-ensemble prediction (Lakshminarayanan et al. 2017).

    Each member returns a Gaussian (mu_k, var_k) in standardised label units.
    The ensemble mean is the average mu; its variance is the average var
    (noise the data cannot resolve, e.g. the fc-t* trade-off) plus the spread
    of the mu (disagreement between networks, i.e. model uncertainty).
    Returns mean and sd in physical label units, each (B, 3).
    """
    mus, vars_ = [], []
    for p in members:
        out = forward(p, x)
        mus.append(out[:, :N_OUT])
        vars_.append(np.exp(np.clip(out[:, N_OUT:], -12.0, 6.0)))
    mus, vars_ = np.stack(mus), np.stack(vars_)
    mu = mus.mean(axis=0)
    var = vars_.mean(axis=0) + mus.var(axis=0)
    return mu * y_std + y_mean, np.sqrt(var) * y_std
