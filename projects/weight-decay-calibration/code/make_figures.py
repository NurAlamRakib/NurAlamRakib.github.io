"""Generate the five camera-ready figures (PNG, 600 dpi) for the paper."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.special import softmax

from caliblib import LAMBDAS, LOGDIR, get_data

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

# Okabe-Ito palette
BLUE = "#0072B2"
NAVY = "#1F3A5F"
VERM = "#D55E00"
GREEN = "#009E73"
ORANGE = "#E69F00"
PURPLE = "#CC79A7"
SKY = "#56B4E9"
GREY = "#666666"
BLACK = "#222222"
DS_COL = {"synthetic": ORANGE, "breast": GREEN, "digits": BLUE, "mnist": PURPLE}
DS_LABEL = {"synthetic": "Synthetic", "breast": "Breast Cancer", "digits": "Digits", "mnist": "MNIST"}
DS_ORDER = ["synthetic", "breast", "digits", "mnist"]
LAM_TICKS = ["0", r"$10^{-4}$", r"$3{\times}10^{-4}$", r"$10^{-3}$",
             r"$3{\times}10^{-3}$", r"$10^{-2}$", r"$3{\times}10^{-2}$", r"$10^{-1}$"]
TICK_IDX = [0, 3, 5, 7]
TICK_LAB = ["0", r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$"]

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 7,
    "axes.titlesize": 7,
    "axes.labelsize": 7,
    "xtick.labelsize": 6.3,
    "ytick.labelsize": 6.3,
    "legend.fontsize": 6.0,
    "axes.linewidth": 0.55,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 600,
    "figure.dpi": 200,
})


def savefig(fig, name):
    fig.savefig(FIG / name, dpi=600, bbox_inches="tight", pad_inches=0.015, facecolor="white")
    plt.close(fig)
    print("saved", name)


def fig1():
    agg = pd.read_csv(RES / "agg_mlp.csv")
    fig, axes = plt.subplots(4, 2, figsize=(3.42, 6.55), sharex=True)
    fig.subplots_adjust(left=0.155, right=0.985, top=0.895, bottom=0.082, hspace=0.44, wspace=0.30)
    for r, ds in enumerate(DS_ORDER):
        g = agg[agg["dataset"] == ds].sort_values("lam")
        x = np.arange(len(g))
        for c in range(2):
            ax = axes[r, c]
            if c == 0:
                base_m, base_s = g["nll_mean"].values, g["nll_std"].fillna(0).values
                ts_m, ts_s = g["tsn_nll_mean"].values, g["tsn_nll_std"].fillna(0).values
                ax.fill_between(x, base_m - base_s, base_m + base_s, color=BLUE, alpha=0.13, lw=0)
                ax.plot(x, base_m, color=BLUE, lw=1.05, marker="o", ms=2.6, mfc="white", mew=0.7, label="Base")
                ax.fill_between(x, ts_m - ts_s, ts_m + ts_s, color=VERM, alpha=0.10, lw=0)
                ax.plot(x, ts_m, color=VERM, lw=1.0, ls="--", marker="s", ms=2.2, mfc="white", mew=0.65, label="TS-NLL")
            else:
                base_m, base_s = g["ece_mean"].values, g["ece_std"].fillna(0).values
                ts_m, ts_s = g["tsn_ece_mean"].values, g["tsn_ece_std"].fillna(0).values
                te_m = g["tse_ece_mean"].values
                ax.fill_between(x, base_m - base_s, base_m + base_s, color=BLUE, alpha=0.13, lw=0)
                ax.plot(x, base_m, color=BLUE, lw=1.05, marker="o", ms=2.6, mfc="white", mew=0.7, label="Base")
                ax.fill_between(x, ts_m - ts_s, ts_m + ts_s, color=VERM, alpha=0.10, lw=0)
                ax.plot(x, ts_m, color=VERM, lw=1.0, ls="--", marker="s", ms=2.2, mfc="white", mew=0.65, label="TS-NLL")
                ax.plot(x, te_m, color=GREEN, lw=0.95, ls=":", marker="^", ms=2.0, mfc="white", mew=0.6, label="TS-ECE")
            vals = np.concatenate([g["nll_mean"].values, g["ece_mean"].values, g["tsn_nll_mean"].values, g["tsn_ece_mean"].values, g["tse_ece_mean"].values])
            # per-panel limits
            if c == 0:
                top = max((g["nll_mean"] + g["nll_std"].fillna(0)).max(), (g["tsn_nll_mean"] + g["tsn_nll_std"].fillna(0)).max())
                ax.set_ylim(0, top * 1.10)
            else:
                top = max((g["ece_mean"] + g["ece_std"].fillna(0)).max(), (g["tsn_ece_mean"] + g["tsn_ece_std"].fillna(0)).max())
                ax.set_ylim(0, top * 1.12)
            ax.set_xlim(-0.35, 7.35)
            ax.set_xticks(np.arange(8))
            if r < 3:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xticks(TICK_IDX)
                ax.set_xticklabels(TICK_LAB, fontsize=6.0)
            ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4, min_n_ticks=3))
            ax.tick_params(axis="y", labelsize=5.8, pad=1.5)
            if c == 0:
                ax.set_ylabel("NLL" if r == 0 else "", fontsize=6.8)
                ax.text(0.035, 0.945, DS_LABEL[ds], transform=ax.transAxes, ha="left", va="top",
                        fontsize=6.5, fontweight="bold", color="#111111",
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75))
            else:
                ax.set_ylabel("ECE" if r == 0 else "", fontsize=6.8)
            if r == 3:
                ax.set_xlabel(r"$\lambda$", fontsize=7.6, labelpad=1)
    handles = [Line2D([0], [0], color=BLUE, lw=1.2, marker="o", ms=3, mfc="white", mew=0.7, label="Base"),
               Line2D([0], [0], color=VERM, lw=1.1, ls="--", marker="s", ms=2.8, mfc="white", mew=0.7, label="TS-NLL"),
               Line2D([0], [0], color=GREEN, lw=1.0, ls=":", marker="^", ms=2.8, mfc="white", mew=0.6, label="TS-ECE")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.56, 0.996), ncol=3, frameon=False,
               handlelength=1.8, columnspacing=0.9, handletextpad=0.4, fontsize=6.4)
    fig.text(0.345, 0.940, "Test NLL (mean $\\pm$ s.d.)", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    fig.text(0.758, 0.940, "Test ECE (mean $\\pm$ s.d.)", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    savefig(fig, "fig1_lambda_paths.png")


def fig2():
    q = pd.read_csv(RES / "ts_quadrants_mlp.csv").set_index("dataset").loc[DS_ORDER]
    fig = plt.figure(figsize=(3.42, 4.7))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.05], hspace=0.30, left=0.155, right=0.98, top=0.965, bottom=0.085)
    ax = fig.add_subplot(gs[0])
    cats = ["both_imp", "nll_imp_ece_worse", "nll_worse_ece_imp", "both_worse"]
    cols = [GREEN, SKY, ORANGE, "#B0B0B0"]
    lbs = ["NLL better, ECE better", "NLL better, ECE worse", "NLL worse, ECE better", "NLL worse, ECE worse"]
    x = np.arange(4)
    bottom = np.zeros(4)
    for cat, col, lb in zip(cats, cols, lbs):
        vals = q[cat].values / q["n"].values * 100
        ax.bar(x, vals, bottom=bottom, width=0.66, color=col, edgecolor="white", linewidth=0.35, label=lb)
        for i, v in enumerate(vals):
            if v >= 13:
                ax.text(x[i], bottom[i] + v / 2, f"{int(q[cat].values[i])}", ha="center", va="center",
                        fontsize=5.6, color="white" if cat in ("both_imp", "nll_worse_ece_imp") else "#111111")
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels(["Synthetic", "Breast", "Digits", "MNIST"], fontsize=6.3)
    ax.set_ylabel("Runs (%)", fontsize=7)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.legend(loc="lower center", bbox_to_anchor=(0.46, 1.02), ncol=2, frameon=False, fontsize=5.65,
              handlelength=1.0, handletextpad=0.35, columnspacing=0.8, labelspacing=0.25)
    ax.text(-0.14, 1.02, "(a)", transform=ax.transAxes, fontsize=7.5, fontweight="bold", ha="left")
    # panel b
    ax2 = fig.add_subplot(gs[1])
    agg = pd.read_csv(RES / "agg_mlp.csv")
    for ds in DS_ORDER:
        g = agg[agg["dataset"] == ds].sort_values("lam")
        xx = np.arange(len(g))
        ax2.plot(xx, g["T_nll_mean"], color=DS_COL[ds], lw=1.0, marker="o", ms=2.6, mfc="white", mew=0.65,
                 label=DS_LABEL[ds])
    ax2.axhline(1.0, color="#333333", lw=0.6, ls=(0, (3, 2)))
    ax2.set_yscale("log")
    ax2.set_yticks([0.3, 0.5, 0.7, 1, 1.5, 2, 3, 4])
    ax2.set_yticklabels(["0.3", "0.5", "0.7", "1", "1.5", "2", "3", "4"])
    ax2.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax2.set_ylim(0.28, 6.2)
    ax2.set_xlim(-0.35, 7.35)
    ax2.set_xticks(TICK_IDX)
    ax2.set_xticklabels(TICK_LAB, fontsize=6.3)
    ax2.set_xlabel(r"$\lambda$", fontsize=7.6, labelpad=1)
    ax2.set_ylabel(r"Mean $T_{\mathrm{NLL}}$", fontsize=7)
    ax2.text(7.25, 1.08, "softening", ha="right", va="bottom", fontsize=6.2, color="#333333")
    ax2.text(7.25, 0.92, "sharpening", ha="right", va="top", fontsize=6.2, color="#333333")
    ax2.legend(loc="upper right", ncol=2, frameon=False, fontsize=5.65, handlelength=1.3, columnspacing=0.7,
               handletextpad=0.35, labelspacing=0.25, borderaxespad=0.2)
    ax2.text(-0.14, 1.02, "(b)", transform=ax2.transAxes, fontsize=7.5, fontweight="bold", ha="left")
    savefig(fig, "fig2_ts_story.png")


def _curve(main, ds, lam, Tkind=None, n_bins=10):
    """Equal-mass reliability curve pooled across seeds (descriptive; not ECE)."""
    idx = int(np.argmin(np.abs(np.array(LAMBDAS) - lam)))
    rows = main[(main["dataset"] == ds) & (np.isclose(main["lam"], lam))].sort_values("seed")
    assert len(rows) > 0, (ds, lam)
    all_conf = []
    all_corr = []
    for _, row in rows.iterrows():
        seed = int(row["seed"])
        z = np.load(LOGDIR / f"main_mlp_{ds}_s{seed}_l{idx}.npz")
        _, _, _, yva, _, yte = get_data(ds, seed)
        zz = z["zte"].astype(np.float64)
        T = 1.0 if Tkind is None else float(row[Tkind])
        P = softmax(zz / T, axis=1)
        all_conf.append(P.max(axis=1))
        all_corr.append((P.argmax(axis=1) == yte).astype(float))
    conf = np.concatenate(all_conf)
    corr = np.concatenate(all_corr)
    order = np.argsort(conf, kind="mergesort")
    chunks = np.array_split(order, n_bins)
    x = np.array([conf[ch].mean() for ch in chunks])
    y = np.array([corr[ch].mean() for ch in chunks])
    w = np.array([len(ch) / len(conf) for ch in chunks])
    return x, y, w, float(np.sum(w * np.abs(y - x)))


def _fmt_lam(lam):
    if lam == 0:
        return "0"
    exp = int(np.floor(np.log10(lam)))
    mant = lam / (10 ** exp)
    if abs(mant - 1) < 1e-9:
        return rf"10^{{{exp}}}"
    return rf"{mant:g}\times 10^{{{exp}}}"


def fig3():
    main = pd.concat([pd.read_csv(RES / f"main_mlp_{ds}.csv") for ds in DS_ORDER], ignore_index=True)
    sel = pd.read_csv(RES / "selected_mlp.csv")
    lam_map = {}
    for ds in ("digits", "mnist"):
        for rule in ("val_nll", "val_ece"):
            sub = sel[(sel["dataset"] == ds) & (sel["selection"] == rule)]
            lam_map[(ds, rule)] = float(sub["sel_lam"].mode().iloc[0])

    styles = {
        "base": dict(color=NAVY, marker="o", ls="-", label="Base"),
        "tsn": dict(color=VERM, marker="s", ls="--", label="TS-NLL"),
        "tse": dict(color=GREEN, marker="^", ls=":", label="TS-ECE"),
    }
    rows = ["digits", "mnist"]
    cols = ["val_nll", "val_ece"]
    curves = {}
    min_x = 1.0
    for ds in rows:
        for rule in cols:
            lam = lam_map[(ds, rule)]
            for kind, Tkind in (("base", None), ("tsn", "T_nll"), ("tse", "T_ece")):
                x, y, w, e = _curve(main, ds, lam, Tkind)
                curves[(ds, rule, kind)] = (x, y, w, e)
                min_x = min(min_x, x.min())
    lo = max(0.2, np.floor((min_x - 0.04) * 20) / 20)

    fig, axes = plt.subplots(2, 2, figsize=(3.42, 4.35), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.145, right=0.985, top=0.845, bottom=0.095, hspace=0.34, wspace=0.22)
    for r, ds in enumerate(rows):
        for c, rule in enumerate(cols):
            ax = axes[r, c]
            lam = lam_map[(ds, rule)]
            ax.plot([lo, 1], [lo, 1], color="#222222", lw=0.55, ls=(0, (2, 1.6)), zorder=1)
            for kind in ("base", "tsn", "tse"):
                x, y, w, e = curves[(ds, rule, kind)]
                st = styles[kind]
                ax.plot(x, y, color=st["color"], lw=0.95, ls=st["ls"], marker=st["marker"], ms=2.5,
                        mfc="white", mew=0.6, zorder=3 if kind == "tse" else 2)
            ax.set_xlim(lo, 1.0)
            ax.set_ylim(lo, 1.0)
            ax.set_title(f"{DS_LABEL[ds]}, $\\lambda={_fmt_lam(lam)}$", loc="left", fontsize=6.7, pad=2.5)
            ticks = np.arange(np.ceil(lo * 10) / 10, 1.001, 0.1)
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            ax.tick_params(labelsize=5.8, pad=1.2)
            if r == 1:
                ax.set_xlabel("Confidence", fontsize=6.8, labelpad=1)
            if c == 0:
                ax.set_ylabel("Accuracy", fontsize=6.8, labelpad=1)
    handles = [Line2D([0], [0], color=styles[k]["color"], ls=styles[k]["ls"], marker=styles[k]["marker"],
                      ms=3.0, mfc="white", mew=0.65, lw=1.0, label=styles[k]["label"]) for k in ("base", "tsn", "tse")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.56, 0.997), ncol=3, frameon=False,
               handlelength=1.9, columnspacing=0.9, handletextpad=0.35, fontsize=6.3)
    fig.text(0.30, 0.912, "Selected by validation NLL", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    fig.text(0.77, 0.912, "Selected by validation ECE", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    savefig(fig, "fig3_reliability.png")


def fig4():
    nt = pd.read_csv(RES / "noise_paper_table.csv")
    fig, axes = plt.subplots(2, 2, figsize=(3.42, 3.18), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.145, right=0.985, top=0.885, bottom=0.145, hspace=0.32, wspace=0.22)
    for ax, ds in zip(axes.flat, DS_ORDER):
        g = nt[nt["dataset"] == ds].sort_values("noise")
        x = g["noise"].values * 100
        ax.plot(x, g["base_ece"], color=GREY, lw=0.95, ls=":", marker="o", ms=2.6, mfc="white", mew=0.65)
        ax.plot(x, g["sel_ece"], color=BLUE, lw=1.05, ls="-", marker="s", ms=2.6, mfc="white", mew=0.65)
        ax.plot(x, g["sel_tsn_ece"], color=VERM, lw=1.05, ls="--", marker="^", ms=2.6, mfc="white", mew=0.65)
        ax.set_yscale("log")
        ax.set_ylim(0.0045, 0.55)
        ax.set_yticks([0.01, 0.03, 0.1, 0.3])
        ax.set_yticklabels(["0.01", "0.03", "0.10", "0.30"])
        ax.set_xticks([0, 20, 40])
        ax.set_xticklabels(["0", "20", "40"], fontsize=6.2)
        ax.set_title(DS_LABEL[ds], loc="left", fontsize=6.8, pad=2.2)
        ax.tick_params(axis="y", labelsize=5.9, pad=1.2)
        if ds in ("synthetic", "digits"):
            ax.set_ylabel("Test ECE (log scale)", fontsize=6.5, labelpad=1.5)
        if ds in ("digits", "mnist"):
            ax.set_xlabel("Symmetric training-label noise (%)", fontsize=6.6, labelpad=1.5)
    handles = [
        Line2D([0], [0], color=GREY, lw=1.0, ls=":", marker="o", ms=2.8, mfc="white", mew=0.65, label=r"$\lambda=0$ (base)"),
        Line2D([0], [0], color=BLUE, lw=1.1, ls="-", marker="s", ms=2.8, mfc="white", mew=0.65, label=r"$\lambda^\star$ (val-NLL, base)"),
        Line2D([0], [0], color=VERM, lw=1.1, ls="--", marker="^", ms=2.8, mfc="white", mew=0.65, label=r"$\lambda^\star$ + TS-NLL"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.54, 0.997), ncol=3, frameon=False,
               handlelength=1.8, columnspacing=0.65, handletextpad=0.3, fontsize=5.65)
    savefig(fig, "fig4_noise.png")


def fig5():
    agg = pd.read_csv(RES / "size_agg.csv")
    raw = pd.read_csv(RES / "size_mlp_synthetic.csv")
    ns = [50, 200, 800, 3200]
    ncols = {50: VERM, 200: ORANGE, 800: SKY, 3200: BLUE}
    fig = plt.figure(figsize=(3.42, 5.35))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.0, 1.0, 1.05], hspace=0.34, left=0.155, right=0.985, top=0.955, bottom=0.085)
    axn = fig.add_subplot(gs[0])
    axe = fig.add_subplot(gs[1], sharex=axn)
    for n in ns:
        g = agg[agg["n_train"] == n].sort_values("lam")
        xx = np.arange(len(g))
        axn.plot(xx, g["nll_mean"], color=ncols[n], lw=1.0, marker="o", ms=2.4, mfc="white", mew=0.6)
        axe.plot(xx, g["ece_mean"], color=ncols[n], lw=1.0, marker="o", ms=2.4, mfc="white", mew=0.6)
    for ax in (axn, axe):
        ax.set_yscale("log")
        ax.set_xlim(-0.35, 7.35)
        ax.set_xticks(TICK_IDX)
        ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax.tick_params(axis="y", labelsize=5.9, pad=1.4)
    axn.tick_params(labelbottom=False)
    axn.set_yticks([0.15, 0.3, 0.6, 1.0])
    axn.set_yticklabels(["0.15", "0.3", "0.6", "1.0"])
    axn.set_ylim(0.13, 1.3)
    axn.set_ylabel("Test NLL", fontsize=6.9)
    axe.set_yticks([0.006, 0.015, 0.04, 0.1])
    axe.set_yticklabels(["0.006", "0.015", "0.04", "0.10"])
    axe.set_ylim(0.0055, 0.2)
    axe.set_ylabel("Test ECE", fontsize=6.9)
    axe.set_xlabel(r"$\lambda$", fontsize=7.5, labelpad=0.5)
    axe.set_xticklabels(TICK_LAB, fontsize=6.3)
    axn.set_title("Synthetic two-moons data (mean test metrics vs. $\\lambda$)", loc="left", fontsize=6.7, pad=3)
    handles = [Line2D([0], [0], color=ncols[n], lw=1.1, marker="o", ms=2.6, mfc="white", mew=0.6, label=f"$n={n}$") for n in ns]
    axn.legend(handles=handles, loc="upper right", ncol=2, frameon=False,
               fontsize=5.4, handlelength=1.2, columnspacing=0.55, handletextpad=0.3, borderaxespad=0.15,
               labelspacing=0.25)
    axn.text(-0.13, 1.02, "(a)", transform=axn.transAxes, fontsize=7.3, fontweight="bold", ha="left")
    axe.text(-0.13, 1.02, "(b)", transform=axe.transAxes, fontsize=7.3, fontweight="bold", ha="left")
    # panel c: validation-selected lambda vs n, four strategies
    axc = fig.add_subplot(gs[2])
    rows = []
    for n in [50, 100, 200, 400, 800, 1600, 3200]:
        for seed in sorted(raw["seed"].unique()):
            g = raw[(raw["n_train"] == n) & (raw["seed"] == seed)]
            if len(g) < 8:
                continue
            r0 = g[g["lam"] == 0].iloc[0]
            sel = g.sort_values(["val_nll", "val_ece"]).iloc[0]
            rows.append(dict(n_train=n, seed=seed, base_nll=r0["nll"], base_tsn_nll=r0["tsn_nll"],
                             sel_nll=sel["nll"], sel_tsn_nll=sel["tsn_nll"]))
    dd = pd.DataFrame(rows).groupby("n_train").mean(numeric_only=True).reset_index()
    axc.plot(dd["n_train"], dd["base_nll"], color=GREY, lw=1.05, ls=":", marker="o", ms=2.7, mfc="white", mew=0.65,
             label=r"$\lambda=0$")
    axc.plot(dd["n_train"], dd["base_tsn_nll"], color=ORANGE, lw=1.05, ls="--", marker="^", ms=2.7, mfc="white", mew=0.65,
             label=r"$\lambda=0$ + TS-NLL")
    axc.plot(dd["n_train"], dd["sel_nll"], color=BLUE, lw=1.1, ls="-", marker="s", ms=2.7, mfc="white", mew=0.65,
             label=r"$\lambda^\star$ (val-NLL)")
    axc.plot(dd["n_train"], dd["sel_tsn_nll"], color=GREEN, lw=1.05, ls=(0, (3, 1.4)), marker="D", ms=2.4, mfc="white", mew=0.6,
             label=r"$\lambda^\star$ + TS-NLL")
    axc.set_xscale("log", base=2)
    axc.set_xticks([50, 100, 200, 400, 800, 1600, 3200])
    axc.set_xticklabels(["50", "100", "200", "400", "800", "1600", "3200"], fontsize=5.9)
    axc.minorticks_off()
    axc.set_xlabel("Training-set size $n$ (log scale)", fontsize=6.8, labelpad=1.5)
    axc.set_ylabel("Test NLL", fontsize=6.9)
    axc.set_ylim(0.1, 1.05)
    axc.legend(loc="upper right", ncol=2, frameon=False, fontsize=5.45, handlelength=1.55, columnspacing=0.5,
               handletextpad=0.3, labelspacing=0.22, borderaxespad=0.1)
    axc.text(-0.13, 1.02, "(c)", transform=axc.transAxes, fontsize=7.3, fontweight="bold", ha="left")
    savefig(fig, "fig5_size.png")


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()
