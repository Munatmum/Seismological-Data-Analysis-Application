"""
Train the source-parameter CNN ensemble on synthetic spectra (needs PyTorch).

    python -m modules.ml.source_params.train_cnn --n-train 300000 --members 5

Writes ``weights/spectral_cnn_v2.npz`` (all members + label scaling) and
``weights/spectral_cnn_v2.json`` (priors, training settings and held-out
metrics), which ``model.py`` loads with NumPy alone.

Why synthetic training data: there is no catalogue of earthquakes whose true
Omega0, fc and t* are known.  The network is therefore trained on the forward
model the application already inverts, with deliberate nuisance variation
(site bumps, resonances, fall-off exponent, scatter, noise-limited bands), and
validated against (a) held-out synthetics with known truth and (b) the IB-SPE
MCMC posterior on real spectra.  This is simulation-based inference: the
network learns an amortised approximation of the posterior mean and spread.

Fine-tuning for a region: change ``SynthPriors`` (e.g. a t* range measured for
the Arabian Shield) and retrain; the json records which priors a weight file
was trained with.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import date

import numpy as np

from .cnn_numpy import CONV_LAYERS, DENSE_HIDDEN, N_OUT, forward as np_forward
from .features import N_GRID
from .synth import SynthPriors, make_dataset

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(HERE, "weights", "spectral_cnn_v2")


def build_torch_model():
    import torch.nn as nn

    layers = []
    L = N_GRID
    for cin, cout, k in CONV_LAYERS:
        layers += [nn.Conv1d(cin, cout, k, padding=k // 2), nn.ReLU(), nn.MaxPool1d(2)]
        L //= 2
    conv = nn.Sequential(*layers)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = conv
            self.fc1 = nn.Linear(CONV_LAYERS[-1][1] * L, DENSE_HIDDEN)
            self.fc2 = nn.Linear(DENSE_HIDDEN, 2 * N_OUT)

        def forward(self, x):
            h = self.conv(x).flatten(1)
            return self.fc2(nn.functional.relu(self.fc1(h)))

    return Net()


def export_params(net) -> dict:
    sd = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
    out = {}
    conv_idx = [i for i, m in enumerate(net.conv) if m.__class__.__name__ == "Conv1d"]
    for j, i in enumerate(conv_idx):
        out[f"conv{j}.weight"] = sd[f"conv.{i}.weight"]
        out[f"conv{j}.bias"] = sd[f"conv.{i}.bias"]
    for name in ("fc1", "fc2"):
        out[f"{name}.weight"] = sd[f"{name}.weight"]
        out[f"{name}.bias"] = sd[f"{name}.bias"]
    return out


def gaussian_nll(out, y):
    import torch
    mu, logv = out[:, :N_OUT], out[:, N_OUT:].clamp(-12.0, 6.0)
    return 0.5 * (logv + (y - mu) ** 2 / torch.exp(logv)).mean()


def train_member(X, Y, Xv, Yv, seed, epochs, batch, lr, log):
    import torch
    torch.manual_seed(seed)
    net = build_torch_model()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=epochs * int(np.ceil(len(X) / batch)))
    Xt, Yt = torch.from_numpy(X), torch.from_numpy(Y)
    Xvt, Yvt = torch.from_numpy(Xv), torch.from_numpy(Yv)
    g = torch.Generator().manual_seed(seed)
    best, best_state = np.inf, None
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(Xt), batch):
            idx = perm[i:i + batch]
            # first epochs: plain MSE on the means stabilises the variance head
            out = net(Xt[idx])
            loss = (((out[:, :N_OUT] - Yt[idx]) ** 2).mean() if ep < 2
                    else gaussian_nll(out, Yt[idx]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            v = float(gaussian_nll(net(Xvt), Yvt))
        log(f"  member {seed}: epoch {ep + 1}/{epochs}  val NLL {v:.4f}")
        if v < best:
            best = v
            best_state = {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(best_state)
    return net, best


def evaluate(members, X, Y, y_mean, y_std):
    from .cnn_numpy import predict_ensemble
    mu, sd = predict_ensemble(members, X, y_mean, y_std)
    err = mu - Y
    names = ["log10_omega0_rel", "log10_fc", "tstar_s"]
    res = {}
    for j, n in enumerate(names):
        z = np.abs(err[:, j]) / np.maximum(sd[:, j], 1e-9)
        res[n] = {
            "bias": float(np.mean(err[:, j])),
            "rmse": float(np.sqrt(np.mean(err[:, j] ** 2))),
            "mad": float(np.median(np.abs(err[:, j]))),
            "coverage_68": float(np.mean(z <= 1.0)),
            "coverage_95": float(np.mean(z <= 1.96)),
            "median_sd": float(np.median(sd[:, j])),
        }
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=300_000)
    ap.add_argument("--n-val", type=int, default=20_000)
    ap.add_argument("--n-test", type=int, default=20_000)
    ap.add_argument("--members", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--out", default=DEFAULT_OUT)
    a = ap.parse_args(argv)

    import torch
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    log = lambda s: print(s, flush=True)
    pr = SynthPriors()
    t0 = time.time()
    log("generating synthetic spectra ...")
    X, Y = make_dataset(a.n_train, seed=1, priors=pr)
    Xv, Yv = make_dataset(a.n_val, seed=2, priors=pr)
    Xs, Ys = make_dataset(a.n_test, seed=3, priors=pr)
    log(f"  done in {time.time() - t0:.0f} s")

    y_mean, y_std = Y.mean(axis=0), Y.std(axis=0)
    norm = lambda y: ((y - y_mean) / y_std).astype(np.float32)

    members, np_members, vals = [], [], []
    for k in range(a.members):
        net, v = train_member(X, norm(Y), Xv, norm(Yv), seed=100 + k,
                              epochs=a.epochs, batch=a.batch, lr=a.lr, log=log)
        members.append(net)
        np_members.append(export_params(net))
        vals.append(v)

    # NumPy and PyTorch forward passes must agree
    with torch.no_grad():
        ref = members[0](torch.from_numpy(Xs[:256])).numpy()
    max_diff = float(np.max(np.abs(np_forward(np_members[0], Xs[:256]) - ref)))
    log(f"numpy vs torch max |diff| = {max_diff:.2e}")
    assert max_diff < 1e-3, "NumPy forward pass disagrees with PyTorch"

    metrics = evaluate(np_members, Xs, Ys, y_mean, y_std)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    blob = {"y_mean": y_mean, "y_std": y_std}
    for k, p in enumerate(np_members):
        for name, arr in p.items():
            blob[f"m{k}/{name}"] = arr
    np.savez_compressed(a.out + ".npz", **blob)
    meta = {
        "name": os.path.basename(a.out),
        "created": str(date.today()),
        "description": "1-D CNN deep ensemble: displacement spectrum -> "
                       "log10 Omega0, log10 fc, t* with Gaussian uncertainty",
        "training_data": "synthetic Brune spectra (modules/ml/source_params/synth.py)",
        "priors": pr.to_dict(),
        "n_train": a.n_train, "members": a.members, "epochs": a.epochs,
        "val_nll_per_member": vals,
        "numpy_torch_max_diff": max_diff,
        "heldout_metrics": metrics,
        "torch_version": torch.__version__,
    }
    with open(a.out + ".json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    log(json.dumps(metrics, indent=2))
    log(f"wrote {a.out}.npz  ({time.time() - t0:.0f} s total)")


if __name__ == "__main__":
    main()
