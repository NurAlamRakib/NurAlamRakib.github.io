"""Run all experiments for the weight-decay / temperature-scaling study.

Examples
--------
python run_experiments.py --experiment main_mlp --datasets synthetic breast digits
python run_experiments.py --experiment main_mlp --datasets mnist --seed-start 0 --seed-end 5
python run_experiments.py --experiment main_linear --datasets synthetic breast digits
python run_experiments.py --experiment noise_mlp --datasets synthetic breast digits mnist --seed-start 0 --seed-end 5
python run_experiments.py --experiment size_mlp --seed-start 0 --seed-end 5
"""
from __future__ import annotations

import argparse
import math
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

from caliblib import (DATA_DIR, LAMBDAS, LAMBDAS_NOISE, LOGDIR, RESULTS_DIR, add_symmetric_noise,
                      dataset_cfg, get_data, metrics_from_logits, temperature_suite, train_linear,
                      train_mlp)

warnings.filterwarnings("ignore", category=RuntimeWarning)


def _key_cols(exp):
    if exp == "size_mlp":
        return ["dataset", "seed", "n_train", "lam"]
    if exp == "noise_mlp":
        return ["dataset", "seed", "noise", "lam"]
    return ["dataset", "seed", "lam"]


def _load_existing(csv_path, exp):
    if not csv_path.exists():
        return pd.DataFrame(), set()
    df = pd.read_csv(csv_path)
    keys = _key_cols(exp)
    done = set(tuple(round(float(r[k]), 8) if k == "lam" else r[k] for k in keys) for _, r in df.iterrows())
    return df, done


def _row_key(exp, dataset, seed, lam, noise=0.0, n_train=0):
    if exp == "size_mlp":
        return (dataset, int(seed), int(n_train), round(float(lam), 8))
    if exp == "noise_mlp":
        return (dataset, int(seed), float(noise), round(float(lam), 8))
    return (dataset, int(seed), round(float(lam), 8))


def _append(csv_path, rows):
    df = pd.DataFrame(rows)
    if csv_path.exists():
        old = pd.read_csv(csv_path)
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(csv_path, index=False)


def _eval_row(exp, model_name, dataset, seed, lam, noise, cfg, ztr, zva, zte, ytr, yva, yte, info,
              hidden="64,64", n_flipped=0):
    vm = metrics_from_logits(zva, yva)
    ts = temperature_suite(zva, yva, zte, yte)
    row = {
        "experiment": exp, "model": model_name, "dataset": dataset, "seed": int(seed),
        "lam": float(lam), "noise": float(noise), "n_flipped": int(n_flipped),
        "n_train": int(len(ytr)), "n_val": int(len(yva)), "n_test": int(len(yte)),
        "d": int(ztr.shape[1]), "K": int(max(int(ytr.max()), int(yva.max()), int(yte.max())) + 1),
        "epochs": cfg.get("epochs"), "steps": info.get("steps"), "batch": cfg.get("batch"),
        "lr": cfg.get("lr"), "hidden": hidden,
        "runtime_sec": info.get("runtime"), "final_ce": info.get("final_ce"), "norm_sq": info.get("norm_sq"),
    }
    for k in ("acc", "nll", "brier", "ece", "mce", "rmsce", "ace", "cw_ece", "conf", "logit_sd"):
        row["val_" + k] = vm[k]
        row[k] = ts["base_" + k]
    row["conf_minus_acc"] = row["conf"] - row["acc"]
    for Tname in ("T_nll", "T_brier", "T_ece"):
        row[Tname] = ts[Tname]
    for tag in ("tsn", "tsb", "tse"):
        for k in ("acc", "nll", "brier", "ece", "mce", "rmsce", "ace", "cw_ece", "conf", "logit_sd"):
            row[f"{tag}_{k}"] = ts[f"{tag}_{k}"]
    return row


def run_mlp_generic(exp, datasets, seeds, lams, noise_mode=False, size_mode=False):
    model_name = "mlp"
    for dataset in datasets:
        if size_mode:
            csv_path = RESULTS_DIR / f"{exp}_{dataset}.csv"
            out_label = dataset
        elif noise_mode:
            csv_path = RESULTS_DIR / f"{exp}_{dataset}.csv"
            out_label = dataset
        else:
            csv_path = RESULTS_DIR / f"{exp}_{dataset}.csv"
            out_label = dataset
        df, done = _load_existing(csv_path, exp)
        if size_mode:
            sizes = [50, 100, 200, 400, 800, 1600, 3200]
            jobs = [(seed, nsz) for seed in seeds for nsz in sizes]
        elif noise_mode:
            rates = [0.0, 0.2, 0.4]
            jobs = [(seed, rate) for seed in seeds for rate in rates]
        else:
            jobs = [(seed, None) for seed in seeds]
        for seed, extra in jobs:
            for lam in lams:
                nsz = extra if size_mode else None
                rate = extra if noise_mode else 0.0
                key = _row_key("size_mlp" if size_mode else ("noise_mlp" if noise_mode else exp),
                               out_label, seed, lam, noise=rate, n_train=nsz or 0)
                if key in done:
                    continue
                data_name = dataset
                if noise_mode and dataset == "mnist":
                    data_name = "mnist_small"
                cfg = dataset_cfg("synthetic_size" if size_mode else data_name, seed, noise=rate,
                                  n_train=nsz, steps=1400 if size_mode else None)
                Xtr, ytr, Xva, yva, Xte, yte = get_data("synthetic_size" if size_mode else data_name, seed, n_train=nsz)
                n_flip = 0
                ytr_fit = ytr
                if noise_mode and rate > 0:
                    K = cfg["K"]
                    ytr_fit, n_flip = add_symmetric_noise(ytr, rate, seed, K)
                    if not np.array_equal(np.unique(ytr_fit), np.arange(K)):
                        # extremely unlikely with these sizes; keep original labels if a class vanishes
                        ytr_fit, n_flip = add_symmetric_noise(ytr, rate, seed + 17, K)
                t0 = time.time()
                model, ztr, zva, zte, info = train_mlp(
                    Xtr, ytr_fit, Xva, Xte, lam=lam, seed=seed, hidden=(64, 64),
                    epochs=cfg.get("epochs") or 0, batch=cfg.get("batch", 128), lr=cfg.get("lr", 0.05),
                    steps=cfg.get("steps"), verbose=False)
                row = _eval_row("size_mlp" if size_mode else ("noise_mlp" if noise_mode else exp),
                                model_name, out_label, seed, lam, rate, cfg, ztr, zva, zte,
                                ytr_fit, yva, yte, info, n_flipped=n_flip)
                row["runtime_sec"] = time.time() - t0
                # save logits for every run (needed for reliability diagrams / metric sensitivity)
                tag = f"{exp}_{out_label}_s{seed}"
                if size_mode:
                    tag += f"_n{nsz}"
                if noise_mode:
                    tag += f"_e{int(round(rate*100))}"
                tag += f"_l{lams.index(lam)}"
                np.savez_compressed(LOGDIR / (tag + ".npz"), zva=zva.astype(np.float32), zte=zte.astype(np.float32))
                _append(csv_path, [row])
                done.add(key)
                print(f"[{time.strftime('%H:%M:%S')}] {exp} {out_label} seed={seed} extra={extra} lam={lam:g} "
                      f"acc={row['acc']:.4f} nll={row['nll']:.4f} ece={row['ece']:.4f} "
                      f"T={row['T_nll']:.2f} ts_ece={row['tsn_ece']:.4f} ({row['runtime_sec']:.1f}s)", flush=True)


def run_linear(datasets, seeds, overwrite=False):
    for dataset in datasets:
        exp = "main_linear"
        csv_path = RESULTS_DIR / f"{exp}_{dataset}.csv"
        df, done = _load_existing(csv_path, exp)
        for seed in seeds:
            cfg = dataset_cfg(dataset, seed)
            Xtr, ytr, Xva, yva, Xte, yte = get_data(dataset, seed)
            for lam in LAMBDAS:
                key = _row_key(exp, dataset, seed, lam)
                if key in done and not overwrite:
                    continue
                (W, b), ztr, zva, zte, info = train_linear(Xtr, ytr, Xva, Xte, lam=lam, seed=seed)
                row = _eval_row(exp, "linear", dataset, seed, lam, 0.0, cfg, ztr, zva, zte,
                                ytr, yva, yte, info, hidden="none")
                row["train_acc"] = float((ztr.argmax(1) == ytr).mean())
                _append(csv_path, [row])
                np.savez_compressed(LOGDIR / f"{exp}_{dataset}_s{seed}_l{LAMBDAS.index(lam)}.npz",
                                    zva=zva.astype(np.float32), zte=zte.astype(np.float32))
                done.add(key)
                print(f"[{time.strftime('%H:%M:%S')}] {exp} {dataset} seed={seed} lam={lam:g} "
                      f"acc={row['acc']:.4f} nll={row['nll']:.4f} ece={row['ece']:.4f} nit={info['steps']} "
                      f"({info['runtime']:.1f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True,
                    choices=["main_mlp", "main_linear", "noise_mlp", "size_mlp"])
    ap.add_argument("--datasets", nargs="*", default=["synthetic", "breast", "digits", "mnist"])
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--seed-end", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.experiment == "main_mlp":
        seeds = list(range(args.seed_start, args.seed_end if args.seed_end is not None else 10))
        # allow MNIST to default to its own five seeds when no explicit end is given
        for ds in args.datasets:
            if ds == "mnist" and args.seed_end is None:
                seeds_ds = list(range(args.seed_start, 5))
            else:
                seeds_ds = seeds
            run_mlp_generic("main_mlp", [ds], seeds_ds, LAMBDAS)
    elif args.experiment == "main_linear":
        seeds = list(range(args.seed_start, args.seed_end if args.seed_end is not None else 10))
        run_linear(args.datasets, seeds)
    elif args.experiment == "noise_mlp":
        seeds = list(range(args.seed_start, args.seed_end if args.seed_end is not None else 5))
        run_mlp_generic("noise_mlp", args.datasets, seeds, LAMBDAS_NOISE, noise_mode=True)
    elif args.experiment == "size_mlp":
        seeds = list(range(args.seed_start, args.seed_end if args.seed_end is not None else 5))
        run_mlp_generic("size_mlp", ["synthetic"], seeds, LAMBDAS, size_mode=True)


if __name__ == "__main__":
    main()
