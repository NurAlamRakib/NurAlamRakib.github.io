"""Aggregate experiment outputs, perform validation-based selection and paired tests."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
DATASETS = ["synthetic", "breast", "digits", "mnist"]
TEST_METRICS = ["acc", "nll", "brier", "ece", "cw_ece", "ace", "mce", "conf", "logit_sd"]
TS_METRICS = ["acc", "nll", "brier", "ece", "cw_ece", "ace", "mce", "conf"]


def load_main(model="mlp"):
    frames = []
    for ds in DATASETS if model == "mlp" else ["synthetic", "breast", "digits"]:
        p = RES / f"main_{model}_{ds}.csv"
        if p.exists():
            df = pd.read_csv(p)
            frames.append(df)
    return pd.concat(frames, ignore_index=True)


def add_selection(df, rules=("acc", "nll", "ece", "brier", "ace")):
    out = []
    for (ds, seed), g in df.groupby(["dataset", "seed"], sort=False):
        # unregularized baseline
        out.append(g[g["lam"] == 0.0].assign(selection="unreg", sel_lam=0.0))
        for rule in rules:
            if rule == "acc":
                idx = g.sort_values(["val_acc", "val_nll"], ascending=[False, True]).index[0]
            elif rule == "nll":
                idx = g.sort_values(["val_nll", "val_ece"], ascending=[True, True]).index[0]
            elif rule == "ece":
                idx = g.sort_values(["val_ece", "val_nll"], ascending=[True, True]).index[0]
            elif rule == "brier":
                idx = g.sort_values(["val_brier", "val_nll"], ascending=[True, True]).index[0]
            elif rule == "ace":
                idx = g.sort_values(["val_ace", "val_nll"], ascending=[True, True]).index[0]
            else:
                raise ValueError(rule)
            out.append(g.loc[[idx]].assign(selection="val_" + rule, sel_lam=float(g.loc[idx, "lam"])))
    return pd.concat(out, ignore_index=True)


def mean_std_table(sel, value_cols=None, group_cols=("dataset", "selection")):
    value_cols = value_cols or [c for c in sel.columns if c.startswith("ts") or c in TEST_METRICS or c in ("T_nll", "T_brier", "T_ece", "sel_lam")]
    rows = []
    for keys, g in sel.groupby(list(group_cols), sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        row["nseeds"] = len(g)
        for c in value_cols:
            row[c + "_mean"] = g[c].mean()
            row[c + "_std"] = g[c].std(ddof=1) if len(g) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_lambda(df, value_cols=None):
    value_cols = value_cols or [c for c in df.columns if c.startswith("ts") or c in TEST_METRICS or c in ("T_nll", "T_brier", "T_ece", "val_nll", "val_ece", "val_acc", "val_brier", "val_cw_ece", "val_ace")]
    rows = []
    for (ds, lam), g in df.groupby(["dataset", "lam"], sort=False):
        row = dict(dataset=ds, lam=lam, nseeds=len(g))
        for c in value_cols:
            row[c + "_mean"] = g[c].mean()
            row[c + "_std"] = g[c].std(ddof=1) if len(g) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_ci(diff, n_boot=20000, seed=123):
    rng = np.random.RandomState(seed)
    diff = np.asarray(diff, dtype=float)
    boots = np.array([rng.choice(diff, size=len(diff), replace=True).mean() for _ in range(n_boot)])
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def paired_tests(sel, metrics=("acc", "nll", "brier", "ece", "cw_ece", "ace")):
    rows = []
    pairs = [("val_acc", "val_nll"), ("val_nll", "val_ece"), ("val_acc", "val_ece"), ("val_ece", "val_brier")]
    for ds in sel["dataset"].unique():
        for a, b in pairs:
            da = sel[(sel["dataset"] == ds) & (sel["selection"] == a)].set_index("seed")
            db = sel[(sel["dataset"] == ds) & (sel["selection"] == b)].set_index("seed")
            common = da.index.intersection(db.index)
            if len(common) < 2:
                continue
            for m in metrics:
                diff = (da.loc[common, m] - db.loc[common, m]).astype(float)
                try:
                    tt = stats.ttest_rel(da.loc[common, m].astype(float), db.loc[common, m].astype(float))
                    p = float(tt.pvalue)
                except Exception:
                    p = float("nan")
                lo, hi = bootstrap_ci(diff.values)
                rows.append(dict(dataset=ds, pair=f"{a}_minus_{b}", metric=m, n=len(common),
                                 mean_diff=float(diff.mean()), std_diff=float(diff.std(ddof=1)),
                                 ci_lo=lo, ci_hi=hi, p_value=p))
    return pd.DataFrame(rows)


def ts_counts(df, scope="all"):
    rows = []
    for ds, g in df.groupby("dataset", sort=False):
        d_nll = g["tsn_nll"] - g["nll"]
        d_ece = g["tsn_ece"] - g["ece"]
        d_brier = g["tsn_brier"] - g["brier"]
        rows.append(dict(dataset=ds, n=len(g),
                         tsn_nll_better=int((d_nll < 0).sum()),
                         tsn_ece_better=int((d_ece < 0).sum()),
                         tsn_ece_worse=int((d_ece > 0).sum()),
                         tsn_brier_better=int((d_brier < 0).sum()),
                         tsn_nll_better_ece_worse=int(((d_nll < 0) & (d_ece > 0)).sum()),
                         tsn_nll_worse_ece_better=int(((d_nll > 0) & (d_ece < 0)).sum()),
                         T_gt1=int((g["T_nll"] > 1).sum()), T_lt1=int((g["T_nll"] < 1).sum()),
                         mean_dnll=float(d_nll.mean()), mean_dece=float(d_ece.mean()), mean_dbrier=float(d_brier.mean())))
    return pd.DataFrame(rows)


def main():
    summary = {}
    for model in ("mlp", "linear"):
        df = load_main(model)
        if df.empty:
            continue
        agg = aggregate_lambda(df)
        agg.to_csv(RES / f"agg_{model}.csv", index=False)
        sel = add_selection(df)
        sel.to_csv(RES / f"selected_{model}.csv", index=False)
        tab = mean_std_table(sel)
        tab.to_csv(RES / f"selected_{model}_summary.csv", index=False)
        pt = paired_tests(sel)
        pt.to_csv(RES / f"paired_tests_{model}.csv", index=False)
        ts = ts_counts(df)
        ts.to_csv(RES / f"ts_counts_{model}.csv", index=False)
        # selection frequencies
        freq = sel[sel["selection"] != "unreg"].groupby(["dataset", "selection", "sel_lam"]).size().reset_index(name="count")
        freq.to_csv(RES / f"selection_freq_{model}.csv", index=False)
        summary[model] = dict(n_rows=len(df), datasets=list(df["dataset"].unique()))
        print(f"\n=== {model.upper()} selected summary (mean over seeds) ===")
        cols = ["dataset", "selection", "nseeds", "sel_lam_mean", "acc_mean", "nll_mean", "brier_mean", "ece_mean", "cw_ece_mean", "conf_mean", "T_nll_mean", "tsn_nll_mean", "tsn_ece_mean", "tse_ece_mean"]
        print(tab[cols].round(4).to_string(index=False))
        print(f"\n=== {model.upper()} TS counts ===")
        print(ts.to_string(index=False))
        print(f"\n=== {model.upper()} selected lambdas frequency ===")
        print(freq.to_string(index=False))

    # ---------------- label noise ----------------
    frames = []
    for ds in ["synthetic", "breast", "digits", "mnist"]:
        p = RES / f"noise_mlp_{ds}.csv"
        if p.exists():
            frames.append(pd.read_csv(p))
    if frames:
        ndf = pd.concat(frames, ignore_index=True)
        ndf.to_csv(RES / "noise_all.csv", index=False)
        sel = add_selection(ndf, rules=("acc", "nll", "ece"))
        sel.to_csv(RES / "noise_selected.csv", index=False)
        # aggregate by dataset, noise, selection
        tab = mean_std_table(sel, group_cols=("dataset", "noise", "selection"))
        tab.to_csv(RES / "noise_selected_summary.csv", index=False)
        agg = []
        for (ds, eta, lam), g in ndf.groupby(["dataset", "noise", "lam"], sort=False):
            row = dict(dataset=ds, noise=eta, lam=lam, nseeds=len(g))
            for c in TEST_METRICS + ["tsn_nll", "tsn_brier", "tsn_ece", "tsn_cw_ece", "tse_ece", "tse_nll", "T_nll", "tsb_brier"]:
                row[c + "_mean"] = g[c].mean(); row[c + "_std"] = g[c].std(ddof=1)
            agg.append(row)
        pd.DataFrame(agg).to_csv(RES / "noise_agg.csv", index=False)
        print("\n=== NOISE selected (val_nll) summary ===")
        cols = ["dataset", "noise", "selection", "nseeds", "sel_lam_mean", "acc_mean", "nll_mean", "ece_mean", "tsn_nll_mean", "tsn_ece_mean", "tse_ece_mean"]
        print(tab[cols].round(4).to_string(index=False))
        ts = ts_counts(ndf)
        ts.to_csv(RES / "noise_ts_counts.csv", index=False)
        print(ts.to_string(index=False))

    # ---------------- data size ----------------
    p = RES / "size_mlp_synthetic.csv"
    if p.exists():
        sdf = pd.read_csv(p)
        rows = []
        for (n, lam), g in sdf.groupby(["n_train", "lam"], sort=False):
            r = dict(n_train=n, lam=lam, nseeds=len(g))
            for c in TEST_METRICS + ["val_nll", "val_ece", "val_acc", "val_brier", "T_nll", "tsn_nll", "tsn_ece", "tsn_brier", "tse_ece", "tse_nll", "tsb_brier"]:
                r[c + "_mean"] = g[c].mean(); r[c + "_std"] = g[c].std(ddof=1)
            rows.append(r)
        sa = pd.DataFrame(rows)
        sa.to_csv(RES / "size_agg.csv", index=False)
        # oracle grid opt per metric and validation-selected per seed
        opt = []
        for n, g in sa.groupby("n_train"):
            for metric in ("nll", "ece", "brier", "acc"):
                if metric == "acc":
                    row = g.sort_values(metric + "_mean", ascending=False).iloc[0]
                else:
                    row = g.sort_values(metric + "_mean", ascending=True).iloc[0]
                opt.append(dict(n_train=n, metric=metric, lam=row["lam"], value=row[metric + "_mean"]))
        pd.DataFrame(opt).to_csv(RES / "size_optima.csv", index=False)
        print("\n=== SIZE optima (mean test) ===")
        print(pd.DataFrame(opt).round(4).to_string(index=False))
        # TS counts by size
        trows = []
        for n, g in sdf.groupby("n_train"):
            trows.append(dict(n_train=n, n=len(g),
                              tsn_nll_better=int(((g["tsn_nll"] - g["nll"]) < 0).sum()),
                              tsn_ece_better=int(((g["tsn_ece"] - g["ece"]) < 0).sum()),
                              tsn_ece_worse=int(((g["tsn_ece"] - g["ece"]) > 0).sum()),
                              mean_dnll=float((g["tsn_nll"] - g["nll"]).mean()),
                              mean_dece=float((g["tsn_ece"] - g["ece"]).mean())))
        pd.DataFrame(trows).to_csv(RES / "size_ts_counts.csv", index=False)
        print(pd.DataFrame(trows).round(4).to_string(index=False))

    (RES / "summary_meta.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
