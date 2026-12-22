"""Recompute all temperature-scaling columns from saved logits with a wide T range.

The first-pass experiment script capped T at 20; a few strongly overconfident
linear models hit that boundary.  This script applies the final protocol
(T in [0.05, 100] for NLL/Brier, T in [0.2, 20] for ECE) to every saved run.
No retraining is performed: all predictions are recovered exactly from the
stored validation and test logits.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from caliblib import LAMBDAS, LAMBDAS_NOISE, LOGDIR, RESULTS_DIR, get_data, temperature_suite


def lam_idx(values, lam):
    vals = np.array(values)
    return int(np.argmin(np.abs(vals - float(lam))))


def process_file(path: Path):
    df = pd.read_csv(path)
    name = path.stem
    updated = 0
    for i, row in df.iterrows():
        ds = row["dataset"]
        seed = int(row["seed"])
        lam = float(row["lam"])
        if name.startswith("main_mlp_"):
            tag = f"main_mlp_{ds}_s{seed}_l{lam_idx(LAMBDAS, lam)}"
            _, _, _, yva, _, yte = get_data(ds, seed)
        elif name.startswith("main_linear_"):
            tag = f"main_linear_{ds}_s{seed}_l{lam_idx(LAMBDAS, lam)}"
            _, _, _, yva, _, yte = get_data(ds, seed)
        elif name.startswith("noise_mlp_"):
            tag = f"noise_mlp_{ds}_s{seed}_e{int(round(float(row['noise'])*100))}_l{lam_idx(LAMBDAS_NOISE, lam)}"
            data_name = "mnist_small" if ds == "mnist" else ds
            _, _, _, yva, _, yte = get_data(data_name, seed)
        elif name.startswith("size_mlp_"):
            nsz = int(row["n_train"])
            tag = f"size_mlp_{ds}_s{seed}_n{nsz}_l{lam_idx(LAMBDAS, lam)}"
            _, _, _, yva, _, yte = get_data("synthetic_size", seed, n_train=nsz)
        else:
            continue
        lp = LOGDIR / (tag + ".npz")
        if not lp.exists():
            print("MISSING", tag, file=sys.stderr)
            continue
        z = np.load(lp)
        ts = temperature_suite(z["zva"].astype(np.float64), yva, z["zte"].astype(np.float64), yte)
        for k in ("T_nll", "T_brier", "T_ece"):
            df.at[i, k] = ts[k]
        for tg in ("tsn", "tsb", "tse"):
            for k in ("acc", "nll", "brier", "ece", "mce", "rmsce", "ace", "cw_ece", "conf", "logit_sd"):
                df.at[i, f"{tg}_{k}"] = ts[f"{tg}_{k}"]
        updated += 1
    df.to_csv(path, index=False)
    print(f"{path.name}: updated {updated}/{len(df)} rows", flush=True)


def main():
    t0 = time.time()
    files = []
    for pat in ("main_mlp_*.csv", "main_linear_*.csv", "noise_mlp_*.csv", "size_mlp_*.csv"):
        files.extend(sorted(RESULTS_DIR.glob(pat)))
    for p in files:
        if p.name.startswith("noise_all") or p.name.startswith("size_agg"):
            continue
        process_file(p)
    print(f"done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
