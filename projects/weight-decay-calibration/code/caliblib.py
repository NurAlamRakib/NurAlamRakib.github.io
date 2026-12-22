"""Core utilities for the weight-decay / temperature-scaling calibration study.

All models, metrics, and temperature-scaling routines are implemented explicitly
so that every number in the accompanying paper can be reproduced from this file.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.datasets import load_breast_cancer, load_digits, make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT.parent / "results"
LOGDIR = RESULTS_DIR / "logits"
for _d in (RESULTS_DIR, LOGDIR):
    _d.mkdir(parents=True, exist_ok=True)

THREADS = int(os.environ.get("CALIB_THREADS", "4"))
torch.set_num_threads(THREADS)

LAMBDAS = [0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
LAMBDAS_NOISE = [0.0, 1e-4, 1e-3, 1e-2, 1e-1]

DATASET_INFO = {
    "synthetic": dict(n_train=800, n_val=1000, n_test=3000, d=2, K=2, epochs=200, batch=128, lr=0.05, seeds=10),
    "breast": dict(n_train=341, n_val=114, n_test=114, d=30, K=2, epochs=200, batch=128, lr=0.05, seeds=10),
    "digits": dict(n_train=1078, n_val=359, n_test=360, d=64, K=10, epochs=200, batch=128, lr=0.05, seeds=10),
    "mnist": dict(n_train=50000, n_val=10000, n_test=10000, d=784, K=10, epochs=25, batch=128, lr=0.05, seeds=5),
    "mnist_small": dict(n_train=12000, n_val=3000, n_test=10000, d=784, K=10, epochs=20, batch=128, lr=0.05, seeds=5),
}


def dataset_cfg(name: str, seed: int, noise: float = 0.0, n_train: int | None = None, steps: int | None = None) -> dict:
    if name == "synthetic_size":
        cfg = dict(n_train=n_train, n_val=1500, n_test=5000, d=2, K=2, epochs=None, batch=32 if n_train <= 128 else (64 if n_train <= 512 else 128), lr=0.05, seeds=5)
        if steps is not None:
            cfg["steps"] = steps
        return cfg
    cfg = dict(DATASET_INFO[name])
    cfg.update(seed=seed, noise=noise)
    if n_train is not None:
        cfg["n_train"] = n_train
    return cfg


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def _mnist_arrays():
    cache = DATA_DIR / "mnist_raw.npz"
    if cache.exists():
        d = np.load(cache)
        return d["Xtr"], d["ytr"], d["Xte"], d["yte"]
    from torchvision import datasets

    raw_dir = DATA_DIR / "MNIST" / "raw"
    have_raw = (raw_dir / "train-images-idx3-ubyte").exists() and (raw_dir / "t10k-images-idx3-ubyte").exists()
    tr = datasets.MNIST(DATA_DIR, train=True, download=not have_raw)
    te = datasets.MNIST(DATA_DIR, train=False, download=not have_raw)
    Xtr = tr.data.numpy().reshape(-1, 784).astype(np.float32) / 255.0
    ytr = tr.targets.numpy().astype(np.int64)
    Xte = te.data.numpy().reshape(-1, 784).astype(np.float32) / 255.0
    yte = te.targets.numpy().astype(np.int64)
    np.savez_compressed(cache, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)
    return Xtr, ytr, Xte, yte


def _standardize(Xtr, others):
    sc = StandardScaler().fit(Xtr)
    Xtr_s = sc.transform(Xtr).astype(np.float32)
    return [Xtr_s] + [sc.transform(X).astype(np.float32) for X in others]


def get_data(name: str, seed: int, n_train: int | None = None):
    """Return Xtr, ytr, Xva, yva, Xte, yte with train-only standardization."""
    if name == "synthetic":
        ntrain = 800 if n_train is None else n_train
        Xpool, ypool = make_moons(n_samples=4000, noise=0.25, random_state=7000)
        Xva, yva = make_moons(n_samples=1000, noise=0.25, random_state=7001)
        Xte, yte = make_moons(n_samples=3000, noise=0.25, random_state=7002)
        rng = np.random.RandomState(seed)
        idx = rng.choice(len(Xpool), size=ntrain, replace=False)
        Xtr, ytr = Xpool[idx], ypool[idx]
        Xtr, Xva, Xte = _standardize(Xtr.astype(np.float32), [Xva.astype(np.float32), Xte.astype(np.float32)])
        return Xtr, ytr.astype(np.int64), Xva, yva.astype(np.int64), Xte, yte.astype(np.int64)
    if name == "synthetic_size":
        ntrain = 800 if n_train is None else n_train
        Xpool, ypool = make_moons(n_samples=4000, noise=0.25, random_state=7100)
        Xva, yva = make_moons(n_samples=1500, noise=0.25, random_state=7101)
        Xte, yte = make_moons(n_samples=5000, noise=0.25, random_state=7102)
        rng = np.random.RandomState(seed)
        idx = rng.choice(len(Xpool), size=ntrain, replace=False)
        Xtr, ytr = Xpool[idx], ypool[idx]
        Xtr, Xva, Xte = _standardize(Xtr.astype(np.float32), [Xva.astype(np.float32), Xte.astype(np.float32)])
        return Xtr, ytr.astype(np.int64), Xva, yva.astype(np.int64), Xte, yte.astype(np.int64)
    if name == "breast":
        d = load_breast_cancer()
        X, y = d.data.astype(np.float32), d.target.astype(np.int64)
        Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.4, random_state=seed, stratify=y)
        Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.5, random_state=seed, stratify=ytmp)
        Xtr, Xva, Xte = _standardize(Xtr, [Xva, Xte])
        return Xtr, ytr, Xva, yva, Xte, yte
    if name == "digits":
        d = load_digits()
        X, y = d.data.astype(np.float32), d.target.astype(np.int64)
        Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.4, random_state=seed, stratify=y)
        Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.5, random_state=seed, stratify=ytmp)
        Xtr, Xva, Xte = _standardize(Xtr, [Xva, Xte])
        return Xtr, ytr, Xva, yva, Xte, yte
    if name in ("mnist", "mnist_small"):
        Xtr_all, ytr_all, Xte_all, yte_all = _mnist_arrays()
        rng = np.random.RandomState(seed)
        idx = rng.permutation(len(Xtr_all))
        if name == "mnist":
            vi, ti = idx[:10000], idx[10000:]
        else:
            vi, ti = idx[:3000], idx[3000:15000]
        Xtr, ytr, Xva, yva, Xte, yte = Xtr_all[ti], ytr_all[ti], Xtr_all[vi], ytr_all[vi], Xte_all, yte_all
        Xtr, Xva, Xte = _standardize(Xtr, [Xva, Xte])
        return Xtr, ytr, Xva, yva, Xte, yte
    raise ValueError(name)


def add_symmetric_noise(y, eta: float, seed: int, K: int):
    if eta <= 0:
        return y.copy(), 0
    rng = np.random.RandomState(seed + 90000 + int(round(eta * 1000)))
    y = np.asarray(y, dtype=np.int64).copy()
    flip = rng.rand(len(y)) < eta
    n_flip = int(flip.sum())
    for i in np.where(flip)[0]:
        choices = [k for k in range(K) if k != y[i]]
        y[i] = choices[rng.randint(len(choices))]
    return y, n_flip


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _ece_from_conf(conf, correct, n_bins=15):
    conf = np.asarray(conf, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    rms = 0.0
    n = len(conf)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b < n_bins - 1:
            mask = (conf > lo) & (conf <= hi)
        else:
            mask = (conf > lo) & (conf <= hi + 1e-12)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        gap = abs(correct[mask].mean() - conf[mask].mean())
        ece += cnt / n * gap
        mce = max(mce, gap)
        rms += cnt / n * gap * gap
    return float(ece), float(mce), float(math.sqrt(rms))


def adaptive_ece(conf, correct, n_bins=15):
    conf = np.asarray(conf, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    order = np.argsort(conf, kind="mergesort")
    chunks = np.array_split(order, n_bins)
    ece = 0.0
    for ch in chunks:
        if len(ch) == 0:
            continue
        ece += len(ch) / len(conf) * abs(correct[ch].mean() - conf[ch].mean())
    return float(ece)


def classwise_ece(P, y, n_bins=15):
    P = np.asarray(P, dtype=np.float64)
    n, K = P.shape
    y_oh = np.eye(K)[y]
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for k in range(K):
        pk = P[:, k]
        yk = y_oh[:, k]
        e = 0.0
        for b in range(n_bins):
            lo, hi = edges[b], edges[b + 1]
            if b < n_bins - 1:
                mask = (pk > lo) & (pk <= hi)
            else:
                mask = (pk > lo) & (pk <= hi + 1e-12)
            cnt = int(mask.sum())
            if cnt:
                e += cnt / n * abs(yk[mask].mean() - pk[mask].mean())
        total += e
    return float(total / K)


def metrics_from_logits(logits, y, n_bins=15, P=None):
    logits = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    if P is None:
        P = softmax(logits, axis=1)
    P = np.clip(np.asarray(P, dtype=np.float64), 1e-15, 1.0)
    P = P / P.sum(axis=1, keepdims=True)
    n, K = P.shape
    y_oh = np.eye(K)[y]
    pred = P.argmax(axis=1)
    conf = P.max(axis=1)
    correct = (pred == y).astype(np.float64)
    acc = float(correct.mean())
    nll = float(-np.log(P[np.arange(n), y]).mean())
    brier = float(np.sum((P - y_oh) ** 2, axis=1).mean())
    ece, mce, rmsce = _ece_from_conf(conf, correct, n_bins)
    ace = adaptive_ece(conf, correct, n_bins)
    cw = classwise_ece(P, y, n_bins)
    logit_sd = float(np.mean(np.std(logits, axis=1))) if K > 1 else 0.0
    return dict(acc=acc, nll=nll, brier=brier, ece=ece, mce=mce, rmsce=rmsce,
                ace=ace, cw_ece=cw, conf=float(conf.mean()), logit_sd=logit_sd)


def ece_from_beta(z, y, beta, n_bins=15):
    z = np.asarray(z, dtype=np.float64) * beta
    m = z.max(axis=1, keepdims=True)
    ez = np.exp(z - m)
    P = ez / ez.sum(axis=1, keepdims=True)
    pred = P.argmax(axis=1)
    conf = P.max(axis=1)
    correct = (pred == np.asarray(y)).astype(np.float64)
    ece, _, _ = _ece_from_conf(conf, correct, n_bins)
    return ece


def nll_from_beta(z, y, beta):
    z = np.asarray(z, dtype=np.float64) * beta
    y = np.asarray(y, dtype=np.int64)
    m = z.max(axis=1, keepdims=True)
    lse = (m + np.log(np.exp(z - m).sum(axis=1, keepdims=True))).squeeze(1)
    return float((lse - z[np.arange(len(y)), y]).mean())


def brier_from_beta(z, y, beta):
    z = np.asarray(z, dtype=np.float64) * beta
    P = softmax(z, axis=1)
    y = np.asarray(y, dtype=np.int64)
    K = P.shape[1]
    y_oh = np.eye(K)[y]
    return float(np.sum((P - y_oh) ** 2, axis=1).mean())


def fit_temperature_nll(zva, yva):
    """Return NLL-optimal temperature T (beta = 1/T in [0.01, 20])."""
    def obj(logbeta):
        return nll_from_beta(zva, yva, math.exp(logbeta))
    res = minimize_scalar(obj, bounds=(math.log(0.01), math.log(20.0)), method="bounded",
                          options={"xatol": 1e-7})
    beta = math.exp(res.x)
    return float(1.0 / beta), float(res.fun)


def _fit_beta_grid(zva, yva, objective, n_grid=351, beta_lo=0.01, beta_hi=20.0):
    betas = np.exp(np.linspace(math.log(beta_lo), math.log(beta_hi), n_grid))
    vals = np.array([objective(zva, yva, b) for b in betas])
    # refine around the best grid point
    i = int(np.argmin(vals))
    lo = betas[max(0, i - 1)]
    hi = betas[min(n_grid - 1, i + 1)]
    fine = np.linspace(lo, hi, 81)
    fvals = np.array([objective(zva, yva, b) for b in fine])
    return float(fine[int(np.argmin(fvals))])


def fit_temperature_brier(zva, yva):
    beta = _fit_beta_grid(zva, yva, brier_from_beta, n_grid=351)
    return float(1.0 / beta)


def fit_temperature_ece(zva, yva, n_bins=15):
    """ECE-optimal temperature on validation; ties broken by validation NLL."""
    betas = np.exp(np.linspace(math.log(0.05), math.log(5.0), 501))
    eces = np.array([ece_from_beta(zva, yva, b, n_bins) for b in betas])
    best = eces.min()
    tied = np.where(eces <= best + 1e-12)[0]
    if len(tied) > 1:
        nlls = np.array([nll_from_beta(zva, yva, betas[j]) for j in tied])
        j = tied[int(np.argmin(nlls))]
    else:
        j = int(tied[0])
    beta = float(betas[j])
    # local continuous refinement around the chosen beta
    lo = max(0.05, beta * 0.95)
    hi = min(5.0, beta * 1.05)
    fine = np.linspace(lo, hi, 41)
    fe = np.array([ece_from_beta(zva, yva, b, n_bins) for b in fine])
    bestf = fe.min()
    tiedf = np.where(fe <= bestf + 1e-12)[0]
    if len(tiedf) > 1:
        fn = np.array([nll_from_beta(zva, yva, fine[jj]) for jj in tiedf])
        beta = float(fine[tiedf[int(np.argmin(fn))]])
    else:
        beta = float(fine[tiedf[0]])
    return float(1.0 / beta)


def temperature_suite(zva, yva, zte, yte, n_bins=15):
    """Evaluate base predictions and three metric-matched temperatures."""
    out = {}
    base = metrics_from_logits(zte, yte, n_bins)
    for k, v in base.items():
        out["base_" + k] = v
    Tn, _ = fit_temperature_nll(zva, yva)
    Tb = fit_temperature_brier(zva, yva)
    Te = fit_temperature_ece(zva, yva, n_bins)
    out.update(T_nll=Tn, T_brier=Tb, T_ece=Te)
    for tag, T in (("tsn", Tn), ("tsb", Tb), ("tse", Te)):
        m = metrics_from_logits(zte / T, yte, n_bins)
        for k, v in m.items():
            out[f"{tag}_{k}"] = v
    return out


# ---------------------------------------------------------------------------
# MLP (explicit forward / backward; SGD with momentum)
# ---------------------------------------------------------------------------

@dataclass
class MLPParams:
    W: list
    b: list


class MLP:
    def __init__(self, din, hidden, K, seed):
        rng = np.random.RandomState(seed)
        dims = [din] + list(hidden) + [K]
        self.W = []
        self.b = []
        for i in range(len(dims) - 1):
            W = (rng.randn(dims[i + 1], dims[i]) * math.sqrt(2.0 / dims[i])).astype(np.float32)
            self.W.append(torch.tensor(W, dtype=torch.float32))
            self.b.append(torch.zeros(dims[i + 1], dtype=torch.float32))

    def forward(self, X, cache=False):
        acts = [X]
        pre = []
        h = X
        for l in range(len(self.W) - 1):
            z = h @ self.W[l].T + self.b[l]
            pre.append(z)
            h = torch.relu(z)
            acts.append(h)
        logits = h @ self.W[-1].T + self.b[-1]
        if cache:
            return logits, acts, pre
        return logits


def train_mlp(Xtr, ytr, Xva, Xte, lam=0.0, seed=0, hidden=(64, 64), epochs=200,
              batch=128, lr=0.05, momentum=0.9, steps=None, verbose=False):
    """Train a ReLU MLP on mean cross-entropy + (lam/2)||W||_F^2.

    Biases are not penalized.  The L2 term is added explicitly to each weight
    gradient (not through a library optimizer).
    """
    rng = np.random.RandomState(seed)
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    ytr_t = torch.tensor(ytr, dtype=torch.long)
    Xva_t = torch.tensor(Xva, dtype=torch.float32)
    Xte_t = torch.tensor(Xte, dtype=torch.float32)
    K = int(max(ytr.max(), 1)) + 1
    model = MLP(Xtr.shape[1], hidden, K, seed=seed)
    vW = [torch.zeros_like(w) for w in model.W]
    vb = [torch.zeros_like(b) for b in model.b]
    n = len(Xtr)
    batch = min(batch, n)
    steps_per_epoch = math.ceil(n / batch)
    if steps is None:
        total_steps = epochs * steps_per_epoch
    else:
        total_steps = int(steps)
        epochs = math.ceil(total_steps / steps_per_epoch)
    step = 0
    t0 = time.time()
    last_loss = float("nan")
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            if step >= total_steps:
                break
            bi = order[s:s + batch]
            xb = Xtr_t[bi]
            yb = ytr_t[bi]
            B = len(bi)
            logits, acts, pre = model.forward(xb, cache=True)
            m = logits.max(dim=1, keepdim=True).values
            logsumexp = m.squeeze(1) + torch.log(torch.exp(logits - m).sum(dim=1))
            ce = (logsumexp - logits[torch.arange(B), yb]).mean()
            last_loss = float(ce.item())
            P = torch.softmax(logits, dim=1)
            dlogits = P.clone()
            dlogits[torch.arange(B), yb] -= 1.0
            dlogits = dlogits / B
            gradsW = [None] * len(model.W)
            gradsb = [None] * len(model.b)
            d = dlogits
            for l in range(len(model.W) - 1, -1, -1):
                gradsW[l] = d.T @ acts[l] + lam * model.W[l]
                gradsb[l] = d.sum(dim=0)
                if l > 0:
                    da = d @ model.W[l]
                    d = da * (pre[l - 1] > 0).float()
            eta = 0.5 * lr * (1.0 + math.cos(math.pi * step / max(total_steps, 1)))
            eta = max(eta, lr * 0.01)
            with torch.no_grad():
                for l in range(len(model.W)):
                    vW[l] = momentum * vW[l] + gradsW[l]
                    vb[l] = momentum * vb[l] + gradsb[l]
                    model.W[l] -= eta * vW[l]
                    model.b[l] -= eta * vb[l]
            step += 1
        if verbose and (ep + 1) % max(1, epochs // 10) == 0:
            print(f"  epoch {ep+1}/{epochs} ce={last_loss:.4f}", flush=True)
        if step >= total_steps:
            break
    with torch.no_grad():
        ztr = model.forward(Xtr_t).numpy().astype(np.float64)
        zva = model.forward(Xva_t).numpy().astype(np.float64)
        zte = model.forward(Xte_t).numpy().astype(np.float64)
    info = dict(steps=step, final_ce=last_loss, runtime=time.time() - t0,
                norm_sq=float(sum(float((w.double() ** 2).sum()) for w in model.W)))
    return model, ztr, zva, zte, info


# ---------------------------------------------------------------------------
# Linear / multinomial logistic regression (L-BFGS, exact convex objective)
# ---------------------------------------------------------------------------

def train_linear(Xtr, ytr, Xva, Xte, lam=0.0, seed=0, maxiter=1000):
    from scipy.optimize import minimize

    Xtr = np.asarray(Xtr, dtype=np.float64)
    Xva = np.asarray(Xva, dtype=np.float64)
    Xte = np.asarray(Xte, dtype=np.float64)
    ytr = np.asarray(ytr, dtype=np.int64)
    n, d = Xtr.shape
    K = int(ytr.max()) + 1
    Y = np.eye(K)[ytr]

    def unpack(theta):
        return theta[:K * d].reshape(K, d), theta[K * d:]

    def fg(theta):
        W, b = unpack(theta)
        z = Xtr @ W.T + b
        m = z.max(axis=1, keepdims=True)
        lse = m.squeeze(1) + np.log(np.exp(z - m).sum(axis=1))
        loss = (lse - z[np.arange(n), ytr]).mean() + 0.5 * lam * np.sum(W * W)
        P = np.exp(z - lse[:, None])
        D = (P - Y) / n
        gW = D.T @ Xtr + lam * W
        gb = D.sum(axis=0)
        return float(loss), np.concatenate([gW.ravel(), gb])

    theta0 = np.zeros(K * d + K)
    t0 = time.time()
    res = minimize(fg, theta0, jac=True, method="L-BFGS-B",
                   options={"maxiter": maxiter, "ftol": 1e-13, "gtol": 1e-8, "maxls": 50})
    W, b = unpack(res.x)
    ztr = Xtr @ W.T + b
    zva = Xva @ W.T + b
    zte = Xte @ W.T + b
    info = dict(steps=int(res.nit), final_ce=float(res.fun), runtime=time.time() - t0,
                norm_sq=float(np.sum(W * W)), success=bool(res.success), status=str(res.message))
    return (W, b), ztr, zva, zte, info
