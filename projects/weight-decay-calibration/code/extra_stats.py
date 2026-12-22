"""Additional analyses used in the paper's tables and figures."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
DATASETS = ["synthetic", "breast", "digits", "mnist"]


def load_main(model):
    frames = []
    for ds in (DATASETS if model == "mlp" else ["synthetic", "breast", "digits"]):
        frames.append(pd.read_csv(RES / f"main_{model}_{ds}.csv"))
    return pd.concat(frames, ignore_index=True)


def operational(df):
    return df[(df["lam"] <= 0.03 + 1e-12) & (df["logit_sd"] > 0.02)].copy()


def ts_metric_table(df, model):
    rows = []
    subsets = [("all", df[df["lam"] <= 0.03 + 1e-12])] + [(ds, df[(df["dataset"] == ds) & (df["lam"] <= 0.03 + 1e-12)]) for ds in df["dataset"].unique()]
    for ds, g in subsets:
        if len(g) == 0:
            continue
        for meth, pref in (("Base", ""), ("TS-NLL", "tsn_"), ("TS-Brier", "tsb_"), ("TS-ECE", "tse_")):
            def col(k):
                return g[k] if pref == "" else g[pref + k]
            row = dict(dataset=ds, model=model, method=meth, n=len(g),
                       nll=col("nll").mean(), brier=col("brier").mean(), ece=col("ece").mean(),
                       cw_ece=col("cw_ece").mean(), ace=col("ace").mean(), logit_sd=col("logit_sd").mean() if pref == "" else np.nan)
            if meth == "Base":
                row["T"] = 1.0
            elif meth == "TS-NLL":
                row["T"] = g["T_nll"].mean()
            elif meth == "TS-Brier":
                row["T"] = g["T_brier"].mean()
            else:
                row["T"] = g["T_ece"].mean()
            rows.append(row)
    return pd.DataFrame(rows)


def ts_quadrants(df, model, tag):
    df = df[df["lam"] <= 0.03 + 1e-12].copy()
    rows = []
    for ds, g in list(df.groupby("dataset")) + ([("ALL", df)] if len(df["dataset"].unique()) > 1 else []):
        dn = g["tsn_nll"] - g["nll"]
        de = g["tsn_ece"] - g["ece"]
        db = g["tsn_brier"] - g["brier"]
        rows.append(dict(model=model, dataset=ds, n=len(g),
                         nll_imp=int((dn < -1e-12).sum()), ece_imp=int((de < -1e-12).sum()),
                         ece_worse=int((de > 1e-12).sum()),
                         nll_imp_ece_worse=int(((dn < -1e-12) & (de > 1e-12)).sum()),
                         nll_worse_ece_imp=int(((dn > 1e-12) & (de < -1e-12)).sum()),
                         both_imp=int(((dn < -1e-12) & (de < -1e-12)).sum()),
                         both_worse=int(((dn > 1e-12) & (de > 1e-12)).sum()),
                         brier_imp=int((db < -1e-12).sum())))
    return pd.DataFrame(rows)


def ts_correlations(df, label, restrict=True):
    g = df[df["lam"] <= 0.03 + 1e-12].copy() if restrict else df.copy()
    g = g[g["logit_sd"] > 0.02].copy()
    g["gap"] = g["conf"] - g["acc"]
    g["d_nll"] = g["tsn_nll"] - g["nll"]
    g["d_ece"] = g["tsn_ece"] - g["ece"]
    g["d_brier"] = g["tsn_brier"] - g["brier"]
    rows = []
    for x in ("gap",):
        for y in ("T_nll", "T_ece", "T_brier", "d_nll", "d_ece", "d_brier"):
            pr = stats.pearsonr(g[x], g[y]); sr = stats.spearmanr(g[x], g[y])
            rows.append(dict(subset=label, x=x, y=y, n=len(g), pearson_r=float(pr.statistic), pearson_p=float(pr.pvalue),
                             spearman_rho=float(sr.statistic), spearman_p=float(sr.pvalue)))
    return pd.DataFrame(rows)


def ts_win_rates(df, model):
    df = df[df["lam"] <= 0.03 + 1e-12].copy()
    rows = []
    for ds, g in list(df.groupby("dataset")) + [("ALL", df)]:
        row = dict(model=model, dataset=ds, n=len(g))
        for metric in ("nll", "brier", "ece"):
            vals = np.vstack([g["tsn_" + metric].values, g["tsb_" + metric].values, g["tse_" + metric].values])
            winners = np.argmin(vals, axis=0)
            # winner is temperature whose *own* metric is being evaluated
            desired = {"nll": 0, "brier": 1, "ece": 2}[metric]
            row[metric + "_own_win_rate"] = float((winners == desired).mean())
            row[metric + "_best_of_three_mean"] = float(vals.min(axis=0).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def noise_table(df):
    rows = []
    for (ds, eta), g in df.groupby(["dataset", "noise"], sort=False):
        base = g[g["lam"] == 0.0]
        sel = []
        for seed, gs in g.groupby("seed"):
            idx = gs.sort_values(["val_nll", "val_ece"]).index[0]
            sel.append(gs.loc[idx])
        sel = pd.DataFrame(sel)
        row = dict(dataset=ds, noise=eta, nseeds=len(sel),
                   base_acc=base["acc"].mean(), base_nll=base["nll"].mean(), base_ece=base["ece"].mean(),
                   base_conf=base["conf"].mean(),
                   sel_lam_mean=sel["lam"].mean(), sel_acc=sel["acc"].mean(), sel_nll=sel["nll"].mean(),
                   sel_brier=sel["brier"].mean(), sel_ece=sel["ece"].mean(), sel_conf=sel["conf"].mean(),
                   sel_T=sel["T_nll"].mean(), sel_tsn_nll=sel["tsn_nll"].mean(), sel_tsn_ece=sel["tsn_ece"].mean(),
                   sel_tsn_brier=sel["tsn_brier"].mean(), sel_tse_ece=sel["tse_ece"].mean(),
                   sel_tse_nll=sel["tse_nll"].mean(), sel_tsn_conf=sel["tsn_conf"].mean(),
                   sel_lam_mode=sel["lam"].mode().iloc[0])
        rows.append(row)
    return pd.DataFrame(rows)


def size_selection(df):
    rows = []
    for (nsz, seed), g in df.groupby(["n_train", "seed"], sort=False):
        idx = g.sort_values(["val_nll", "val_ece"]).index[0]
        rows.append(g.loc[idx])
    sel = pd.DataFrame(rows)
    agg = []
    for nsz, g in sel.groupby("n_train"):
        agg.append(dict(n_train=nsz, nseeds=len(g), sel_lam_mean=g["lam"].mean(), sel_lam_median=g["lam"].median(),
                        val_acc=g["val_acc"].mean(), acc=g["acc"].mean(), nll=g["nll"].mean(),
                        brier=g["brier"].mean(), ece=g["ece"].mean(), conf=g["conf"].mean(),
                        T_nll=g["T_nll"].mean(), tsn_nll=g["tsn_nll"].mean(), tsn_ece=g["tsn_ece"].mean(),
                        tsn_brier=g["tsn_brier"].mean(), tse_ece=g["tse_ece"].mean()))
    return sel, pd.DataFrame(agg)


def main():
    all_corr = []
    for model in ("mlp", "linear"):
        df = load_main(model)
        tt = ts_metric_table(df, model)
        tt.to_csv(RES / f"ts_metric_table_{model}.csv", index=False)
        q = ts_quadrants(df, model, "main")
        q.to_csv(RES / f"ts_quadrants_{model}.csv", index=False)
        c = ts_correlations(df, f"main_{model}")
        c.to_csv(RES / f"ts_correlations_{model}.csv", index=False)
        all_corr.append(c)
        wr = ts_win_rates(df, model)
        wr.to_csv(RES / f"ts_win_rates_{model}.csv", index=False)
        print(f"\n=== {model.upper()} TS metric table ===")
        print(tt[tt.dataset != "all"].round(4).to_string(index=False))
        print(f"\n=== {model.upper()} quadrants ===")
        print(q.round(0).to_string(index=False))
        print(f"\n=== {model.upper()} win rates ===")
        print(wr.round(3).to_string(index=False))
        print(f"\n=== {model.upper()} correlations ===")
        print(c[["subset", "x", "y", "n", "pearson_r", "spearman_rho", "spearman_p"]].round(3).to_string(index=False))

    p = RES / "noise_all.csv"
    if p.exists():
        ndf = pd.read_csv(p)
        nt = noise_table(ndf)
        nt.to_csv(RES / "noise_paper_table.csv", index=False)
        print("\n=== NOISE paper table ===")
        print(nt.round(4).to_string(index=False))
        nc = ts_correlations(ndf, "noise", restrict=False)
        all_corr.append(nc)
        nq = ts_quadrants(ndf, "mlp", "noise")
        nq.to_csv(RES / "noise_quadrants.csv", index=False)
        print("\n=== NOISE quadrant TS-NLL (all nondegenerate incl lam=.1) ===")
        print(nq.round(0).to_string(index=False))

    p = RES / "size_mlp_synthetic.csv"
    if p.exists():
        sdf = pd.read_csv(p)
        sel, agg = size_selection(sdf)
        sel.to_csv(RES / "size_valnll_selected.csv", index=False)
        agg.to_csv(RES / "size_valnll_summary.csv", index=False)
        print("\n=== SIZE validation-NLL selected ===")
        print(agg.round(4).to_string(index=False))
        sc = ts_correlations(sdf, "size", restrict=False)
        all_corr.append(sc)

    pd.concat(all_corr, ignore_index=True).to_csv(RES / "all_ts_correlations.csv", index=False)


if __name__ == "__main__":
    main()
