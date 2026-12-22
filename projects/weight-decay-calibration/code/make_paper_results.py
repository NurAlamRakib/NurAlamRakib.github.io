"""Results, tables, figures, discussion, conclusion and references for the manuscript."""
from __future__ import annotations

import pandas as pd

from docx_utils import figure, h1, h2, item, para, reference, table
from make_paper_static import FIG, RES, lamfmt
from references import REFERENCES

DSNAME = {"synthetic": "Synthetic", "breast": "Breast", "digits": "Digits", "mnist": "MNIST"}
DS_ORDER = ["synthetic", "breast", "digits", "mnist"]


def _rows_selected(model, datasets, rules):
    summ = pd.read_csv(RES / f"selected_{model}_summary.csv")
    rows, mids = [], []
    for di, ds in enumerate(datasets):
        for ri, (rule, label) in enumerate(rules):
            r = summ[(summ["dataset"] == ds) & (summ["selection"] == rule)].iloc[0]
            rows.append([
                DSNAME[ds] if ri == 0 else "",
                label,
                lamfmt(float(r["sel_lam_mean"])),
                f"{100*float(r['acc_mean']):.1f}",
                f"{float(r['nll_mean']):.4f}",
                f"{float(r['ece_mean']):.4f}",
                f"{float(r['cw_ece_mean']):.4f}",
            ])
        if di < len(datasets) - 1:
            mids.append(len(rows) - 1)
    return rows, mids


def table_mlp_selected(doc):
    rows, mids = _rows_selected("mlp", DS_ORDER, [("unreg", "None"), ("val_acc", "Acc."), ("val_nll", "NLL"), ("val_ece", "ECE")])
    table(doc, "II", "MLP test performance of validation-selected weight decay (means over seeds; $\\lambda$ is the mean selected value; None means $\\lambda=0$).",
          [["Data", "Selected by", "$\\lambda$", "Acc.", "NLL", "ECE", "cwECE"]],
          rows, [0.48, 0.64, 0.48, 0.44, 0.48, 0.46, 0.44], font_size=7.1, mid_rules=tuple(mids))


def table_linear_selected(doc):
    rows, mids = _rows_selected("linear", ["synthetic", "breast", "digits"], [("unreg", "None"), ("val_acc", "Acc."), ("val_nll", "NLL"), ("val_ece", "ECE")])
    table(doc, "III", "Linear-model test performance of validation-selected weight decay (means over seeds; $\\lambda$ is the mean selected value; None means $\\lambda=0$).",
          [["Data", "Selected by", "$\\lambda$", "Acc.", "NLL", "ECE", "cwECE"]],
          rows, [0.48, 0.64, 0.48, 0.44, 0.48, 0.46, 0.44], font_size=7.1, mid_rules=tuple(mids))


def table_ts(doc):
    df = pd.read_csv(RES / "ts_metric_table_mlp.csv")
    rows, mids = [], []
    for di, ds in enumerate(DS_ORDER):
        for ri, meth in enumerate(["Base", "TS-NLL", "TS-Brier", "TS-ECE"]):
            r = df[(df["dataset"] == ds) & (df["method"] == meth)].iloc[0]
            rows.append([DSNAME[ds] if ri == 0 else "", meth, f"{r['nll']:.4f}", f"{r['brier']:.4f}",
                         f"{r['ece']:.4f}", f"{r['T']:.2f}"])
        if di < len(DS_ORDER) - 1:
            mids.append(len(rows) - 1)
    table(doc, "IV", "Temperature scaling with metric-matched objectives on MLP runs (means over seeds and $\\lambda\\leq0.03$).",
          [["Data", "Method", "NLL", "Brier", "ECE", "Mean $T$"]],
          rows, [0.52, 0.68, 0.55, 0.55, 0.55, 0.55], font_size=7.2, mid_rules=tuple(mids))


def table_noise(doc):
    df = pd.read_csv(RES / "noise_paper_table.csv")
    rows, mids = [], []
    for di, ds in enumerate(DS_ORDER):
        sub = df[df["dataset"] == ds].sort_values("noise")
        for ri, (_, r) in enumerate(sub.iterrows()):
            rows.append([
                DSNAME[ds] if ri == 0 else "",
                f"{int(round(100*float(r['noise'])))}",
                lamfmt(float(r["sel_lam_mean"])),
                f"{100*float(r['base_acc']):.1f}", f"{100*float(r['sel_acc']):.1f}",
                f"{float(r['base_nll']):.3f}", f"{float(r['sel_nll']):.3f}",
                f"{float(r['base_ece']):.3f}", f"{float(r['sel_ece']):.3f}",
            ])
        if di < len(DS_ORDER) - 1:
            mids.append(len(rows) - 1)
    table(doc, "V", "Weight decay under symmetric training-label noise (five seeds; $\\lambda^\\star$ is the mean validation-NLL-selected value).",
          [["Data", "$\\eta$", "$\\lambda^\\star$", "Accuracy (%)", "", "NLL", "", "ECE", ""],
           ["", "", "", "Base", "WD", "Base", "WD", "Base", "WD"]],
          rows, [0.46, 0.24, 0.40, 0.40, 0.40, 0.38, 0.38, 0.38, 0.38], font_size=6.9, mid_rules=tuple(mids))


def add_results(doc):
    # =====================================================================
    # V. RESULTS AND DISCUSSION
    # =====================================================================
    figure(doc, FIG / "fig1_lambda_paths.png", 3.28,
           "Test NLL and ECE versus $\\lambda$ for the MLP (means over seeds; shaded bands: $\\pm1$ s.d. for the "
           "base model). Solid: base predictions. Dashed: validation-fitted $T_{\\mathrm{NLL}}$. Dotted: "
           "$T_{\\mathrm{ECE}}$. Accuracy is unaffected by temperature scaling. On breast cancer, NLL-optimal "
           "scaling raises average ECE; on digits and MNIST it sharply reduces ECE at large $\\lambda$, and "
           "$T_{\\mathrm{ECE}}$ is generally lower than $T_{\\mathrm{NLL}}$ on ECE.", 1)
    h1(doc, "V", "Results and Discussion")
    para(doc, "This section reports test-set behavior after all choices have been made on validation data. "
              "Unless stated otherwise, numbers are means over seeds and $\\lambda\\leq3\\times10^{-2}$ denotes "
              "the range excluding the severely over-regularized value $10^{-1}$.")

    # ------------------------------ A ------------------------------------
    h2(doc, "A", "The Weight-Decay Landscape Is Metric-Dependent")
    para(doc, "Fig. 1 plots test NLL and ECE against $\\lambda$ for the MLP, and Table II reports "
              "validation-selected operating points. Three observations stand out. First, moderate weight decay "
              "improves accuracy and proper losses substantially. On synthetic data, NLL falls from 0.1743 at "
              "$\\lambda=0$ to 0.1584 at $3\\times10^{-3}$ (9% lower) while accuracy rises from 93.3% to 93.5%. "
              "On breast cancer, NLL falls from 0.0912 to 0.0550 at $10^{-2}$ (40% lower) and accuracy rises from "
              "98.1% to 98.4%. On digits, NLL drops from 0.1809 to 0.0889 at $3\\times10^{-3}$ (51% lower) and "
              "accuracy rises from 96.7% to 97.6%; on MNIST, NLL drops from 0.1832 to 0.0791 (57% lower) and "
              "accuracy rises from 97.2% to 97.7%.")
    para(doc, "Second, the best $\\lambda$ depends on the metric. On digits, ECE is 0.0190 at $10^{-3}$ but "
              "0.0264 at $3\\times10^{-3}$, the NLL-optimal value; at $10^{-2}$ accuracy is still 97.6% while ECE "
              "reaches 0.0513, nearly three times its value at $10^{-3}$. The divergence is similar on MNIST: "
              "accuracy and NLL are best at $3\\times10^{-3}$, but ECE is 0.0037 at $10^{-3}$ versus 0.0101 at "
              "$3\\times10^{-3}$—a factor of 2.7. On breast cancer, ECE is already low at $\\lambda=0$ (0.0211) "
              "and is slightly lower at $3\\times10^{-4}$ (0.0201) than at the NLL optimum (0.0227 at $10^{-2}$). "
              "For synthetic data, the two optima essentially coincide at $3\\times10^{-3}$. In general, the "
              "proper-loss optimum lies at a larger $\\lambda$ than the ECE optimum; accuracy alone is no better "
              "than NLL at revealing this gap.")
    para(doc, "Third, over-regularization produces underconfidence, not benign calibration. At $\\lambda=10^{-1}$, "
              "mean confidence falls below accuracy on every dataset: 79.9% versus 85.6% on synthetic, 92.4% "
              "versus 98.0% on breast, 64.0% versus 91.4% on digits, and 69.1% versus 87.8% on MNIST; ECE "
              "correspondingly rises to 0.0587, 0.0633, 0.2753, and 0.1868. An underfit linear model can make "
              "the opposite mistake look attractive: on synthetic data the logistic model has ECE 0.0213 but "
              "accuracy only 85.8% and NLL 0.3213. Its confidence agrees with its accuracy while both are poor. "
              "This is why calibration must never be reported without accuracy and a proper loss.")
    # ------------------------------ B ------------------------------------
    h2(doc, "B", "What Validation-Based Selection Actually Chooses")
    para(doc, "Table II turns the curves into decisions. On synthetic data all four rules choose "
              "$\\lambda\\in[0.002,0.005]$ and produce test differences smaller than 0.4 percentage points in "
              "accuracy and 0.005 in ECE, so the choice is harmless. On the three real datasets the rules "
              "disagree in a consistent direction.")
    para(doc, "**Breast cancer.** The accuracy rule chooses mean $\\lambda=0.044$ (three of ten seeds choose the "
              "boundary value $10^{-1}$) and yields 98.3% accuracy, NLL 0.0684, and ECE 3.77%. Selecting by "
              "validation NLL (mean $\\lambda=0.024$) gives 98.5% accuracy, NLL 0.0560, and ECE 2.62%; selecting "
              "by validation ECE (mean $\\lambda=0.011$) gives 98.5% accuracy, NLL 0.0577, and ECE 2.10%. The "
              "accuracy-selected model is thus less accurate than the NLL-selected model on average and clearly "
              "worse calibrated. The paired ECE gap between accuracy- and ECE-selected models is 1.67 percentage "
              "points (pp), with bootstrap 95% CI 0.34–3.16 pp (paired $t$-test $p=0.057$), while the accuracy "
              "difference is $-0.18$ pp ($p=0.64$).")
    para(doc, "**Digits.** The NLL rule chooses mean $\\lambda=0.0035$ and reaches 97.7% accuracy, NLL 0.0903, "
              "and ECE 3.02%. The ECE rule chooses $\\lambda=0.0011$ and gives 97.3% accuracy, NLL 0.1176, and "
              "ECE 2.06%. Relative to the NLL-selected model, the ECE-selected model improves ECE by 0.96 pp "
              "(95% CI 0.14–2.00 pp, $p=0.091$) at the cost of 0.36 pp accuracy (CI 0.00–0.81 pp, $p=0.134$) and "
              "0.0273 NLL (CI 0.004–0.057, $p=0.092$). The trade-off is real but modest; the accuracy/NLL rule is "
              "not dominated, it simply optimizes a different target.")
    para(doc, "**MNIST.** The contrast is cleanest because the test set is large and fixed. Validation NLL "
              "(mean $\\lambda=0.0030$) gives 97.70% accuracy, NLL 0.0791, and ECE 1.01%; validation ECE (all "
              "five seeds choose $\\lambda=0.0010$) gives 97.72% accuracy, NLL 0.0815, and ECE 0.37%. The ECE "
              "rule cuts calibration error by 0.64 pp (CI 0.56–0.72 pp, $p=0.0002$) and ACE by 0.69 pp, with no "
              "measurable change in accuracy ($p=0.76$) and a small NLL penalty of 0.0024 ($p=0.18$). Tuning "
              "only for accuracy or likelihood would leave most of this calibration gain unrealized.")
    table_mlp_selected(doc)
    para(doc, "The same analysis with ACE as the selection criterion (not shown in the table) leaves the "
              "conclusion unchanged: validation ACE picks mean $\\lambda=0.00088$ on digits and $0.0010$ on "
              "MNIST, giving test ECE 0.0195 and 0.0037, respectively; on breast it picks $\\lambda=0.018$ and "
              "test ACE 0.0191, still better than the NLL-selected 0.0229. The gap between accuracy/likelihood "
              "and binned calibration is therefore not an artifact of equal-width binning.")
    para(doc, "Table III repeats the exercise for multinomial logistic regression. The qualitative pattern "
              "survives in a convex model. On synthetic data, all linear models underfit (accuracy 85.8%, NLL "
              "about 0.321) and the choice of $\\lambda$ is immaterial. On breast cancer, removing weight decay "
              "produces extreme overconfidence: NLL is 1.205 and ECE 3.76% at $\\lambda=0$; validation NLL "
              "chooses mean $\\lambda=0.0145$ and reaches 98.1% accuracy, NLL 0.0803, and ECE 3.32%. On digits, "
              "validation NLL chooses $\\lambda=0.00056$ (96.7% accuracy, NLL 0.1153, ECE 2.55%), whereas "
              "validation accuracy chooses $\\lambda=0.0029$ (96.8% accuracy, NLL 0.1322, ECE 4.21%, even worse "
              "than the unregularized 4.05%). The paired ECE gap between accuracy- and NLL-selected linear "
              "models on digits is 1.66 pp (CI 0.14–3.51 pp, $p=0.10$). Metric-dependent selection is thus not "
              "an artifact of neural overparameterization.")
    table_linear_selected(doc)

    # ------------------------------ C ------------------------------------
    h2(doc, "C", "Temperature Scaling: Softening, Sharpening, and Metric Conflict")
    para(doc, "Fig. 2(a) classifies all 245 operational MLP runs ($\\lambda\\leq0.03$) by whether validation-fitted "
              "$T_{\\mathrm{NLL}}$ improves test NLL and ECE relative to the base model. Only 150 runs (61%) "
              "improve both; 39 (16%) improve NLL while worsening ECE, 8 (3%) improve ECE while worsening NLL, "
              "and 48 (20%) worsen both. The breakdown by dataset is illuminating: synthetic is mostly benign "
              "(61 both, 5 NLL-only, 2 ECE-only, 2 both worse out of 70), digits is mixed (43, 12, 5, 10), "
              "MNIST has no ECE-only case (26, 7, 0, 2 out of 35), and breast cancer is adverse (20, 15, 1, 34 "
              "out of 70). The linear models show the same pattern: 108 both, 35 NLL-only, 10 ECE-only, and 57 "
              "both worse out of 210. Thus TS optimized for NLL is not a uniform calibration improvement.")
    para(doc, "The breast-cancer failures are not numerical noise. When the base model is already accurate and "
              "nearly calibrated, validation NLL still prefers a large temperature to hedge rare mistakes. For "
              "example, seed 1 at $\\lambda=0$ has 100% test accuracy, NLL 0.0061, and ECE 0.56%; validation "
              "NLL selects $T=3.55$, after which test NLL rises to 0.0528, ECE to 4.73%, and Brier from 0.0015 "
              "to 0.0178. The temperature is doing what likelihood asks—softening confidently correct "
              "predictions—but this is harmful for a model that needs neither accuracy correction nor much "
              "softening.")
    para(doc, "Fig. 2(b) explains the systematic component of these outcomes. At $\\lambda=0$ the mean NLL-optimal "
              "temperature is above one on every dataset (1.28, 3.05, 1.90, and 3.28 for synthetic, breast, "
              "digits, and MNIST), matching the overconfidence visible in the base predictions (mean confidence "
              "95.5%, 99.2%, 98.3%, and 99.1% versus accuracy 93.3%, 98.1%, 96.7%, and 97.2%). As weight decay "
              "increases, $T_{\\mathrm{NLL}}$ falls sharply: from 3.05 to 0.55 on breast, 1.90 to 0.35 on digits, "
              "3.28 to 0.52 on MNIST, and 1.28 to 0.62 on synthetic. At $\\lambda=3\\times10^{-2}$, "
              "$T_{\\mathrm{NLL}}<1$ on every dataset (0.80, 0.48, 0.63, and 0.78 for breast, digits, MNIST, and "
              "synthetic), because weight decay has made the models underconfident. The "
              "Spearman correlation between the baseline confidence gap ($\\mathrm{conf}-\\mathrm{acc}$) and "
              "$T_{\\mathrm{NLL}}$ is 0.69 on the MLP runs and 0.75 on linear runs. Direction is therefore "
              "predictable from the sign of the gap; the magnitude of the ECE gain is not. Averaged over 46 "
              "clearly underconfident runs (gap below $-2$ pp), $T_{\\mathrm{NLL}}$ averages 0.65 and reduces "
              "NLL by 0.036 and ECE by 0.042. In 29 mildly overconfident runs (gap in $(0,0.5]$ pp), it averages "
              "1.81 and raises ECE by 0.009 while reducing NLL by only 0.002.")
    figure(doc, FIG / "fig2_ts_story.png", 3.30,
           "(a) Outcome of validation-fitted $T_{\\mathrm{NLL}}$ relative to the base MLP in each main run with "
           "$\\lambda\\leq3\\times10^{-2}$ (245 runs). Numbers inside bars are run counts in segments covering "
           "at least 13% of runs. (b) Mean NLL-optimal temperature versus $\\lambda$; values above one indicate "
           "softening and values below one indicate sharpening (log scale).", 2)
    para(doc, "Table IV compares the three metric-matched temperatures averaged over all MLP runs with "
              "$\\lambda\\leq0.03$, and Fig. 3 visualizes reliability for the validation-NLL and validation-ECE "
              "choices on the two image datasets. On average, $T_{\\mathrm{NLL}}$ gives the lowest NLL (0.1207 "
              "versus 0.1366 for base), but $T_{\\mathrm{ECE}}$ gives the lowest ECE (0.0176 versus 0.0200 for "
              "$T_{\\mathrm{NLL}}$, a 12% relative reduction) and the lowest ACE (0.0146 versus 0.0175). Mean "
              "Brier scores differ little (0.0598–0.0603 across the three scalings, all below base 0.0619). The "
              "dataset detail matters. On MNIST, $T_{\\mathrm{ECE}}$ is best on both ECE (0.0039 versus 0.0096 "
              "for $T_{\\mathrm{NLL}}$) and NLL (0.1123 versus 0.1146): the NLL-optimal temperature is not "
              "NLL-optimal on test data because it over-softens. On digits, $T_{\\mathrm{ECE}}$ halves ECE "
              "(0.0387 to 0.0200) versus 0.0238 for $T_{\\mathrm{NLL}}$, at nearly identical NLL (0.1220 versus "
              "0.1217). On breast cancer no temperature improves mean ECE over the base 0.0224; $T_{\\mathrm{NLL}}$ "
              "lowers NLL from 0.0743 to 0.0629 but raises ECE to 0.0288, while $T_{\\mathrm{ECE}}$ raises it "
              "less (0.0259). Although each method wins on its target metric in the aggregate, it does so on "
              "only 37–45% of individual runs; validation sampling noise is comparable to the difference "
              "between temperatures.")
    table_ts(doc)
    figure(doc, FIG / "fig3_reliability.png", 3.30,
           "Reliability diagrams for digits and MNIST, using equal-mass confidence bins pooled over seeds. Rows: "
           "models selected by validation NLL ($\\lambda=3\\times10^{-3}$ on both datasets) and validation ECE "
           "($\\lambda=10^{-3}$ on both). Dotted diagonal: perfect reliability. NLL-selected base curves lie "
           "above the diagonal (underconfident), and both scalings move them toward it; ECE-selected base curves "
           "are already closer to the diagonal. These are descriptive curves; exact equal-width ECE values for "
           "seed-averaged models are in Tables II and IV.", 3)
    para(doc, "Linear models reinforce both the direction reversal and the metric conflict. Their unregularized "
              "logits are extreme, so mean $T_{\\mathrm{NLL}}$ at $\\lambda=0$ reaches 85.3 on breast cancer and "
              "7.44 on digits; after validation-NLL selection it drops to 0.82 and 0.91. Over all linear runs "
              "with $\\lambda\\leq0.03$, $T_{\\mathrm{NLL}}$ lowers mean NLL from 0.2635 to 0.1828 and mean Brier "
              "from 0.1046 to 0.1008, but leaves mean ECE almost unchanged (0.0357 to 0.0263 overall, while on "
              "breast it rises from 0.0305 to 0.0354). On digits, both proper loss and ECE improve markedly "
              "(ECE 0.0553 to 0.0225), whereas on breast the divergence mirrors the MLP.")
    para(doc, "**Summary for RQ1–RQ2.** Weight decay is useful on every dataset, but the strength that optimizes "
              "accuracy or NLL is generally too large for ECE. Temperature scaling is not a universal fix: it "
              "moves from softening to sharpening as weight decay grows, and an NLL-fitted temperature can "
              "improve NLL while worsening ECE and Brier, especially when the base model is already accurate. "
              "Choosing the temperature for the metric being reported partially reconciles the criteria, "
              "especially on ECE, but cannot create information or repair an over-softened validation fit.")

    # ------------------------------ D ------------------------------------
    h2(doc, "D", "Label Noise: Weight Decay and Temperature Scaling as Complements")
    para(doc, "Table V and Fig. 4 report the symmetric-noise experiment. With 20% corrupted training labels, "
              "validation-selected weight decay raises accuracy from 80.8% to 90.9% on digits, from 85.8% to "
              "94.2% on MNIST, and from 81.1% to 89.5% on breast cancer; on synthetic data the gain is small "
              "(92.7% to 93.0%) because the two-moons MLP does not memorize the corruptions as strongly at this "
              "sample size. NLL falls in parallel: from 0.9093 to 0.4318 on digits, 0.6148 to 0.4263 on MNIST, "
              "and 0.5896 to 0.3696 on breast cancer. At 40% noise the accuracy gains are even larger on the "
              "image data—digits rises from 63.2% to 73.6% and MNIST from 75.5% to 92.0%—while breast improves "
              "only modestly (67.5% to 69.5%) and synthetic from 83.5% to 84.6%.")
    para(doc, "The effect on calibration is two-sided. On the noisy image datasets weight decay alone leaves "
              "the model underconfident: at 20% noise, confidence is 76.3% versus 90.9% accuracy on digits and "
              "72.7% versus 94.2% on MNIST, so base ECE actually rises (0.1095 to 0.1478 and 0.0552 to 0.2151) "
              "even as accuracy and NLL improve dramatically. Temperature scaling then acts as a sharpening "
              "correction. At 20% noise, $T_{\\mathrm{NLL}}$ averages 0.63 on digits and 0.47 on MNIST and "
              "reduces NLL further (0.4318 to 0.3426 and 0.4263 to 0.2214) and ECE to 0.0486 and 0.0088. At 40% "
              "noise it reduces MNIST ECE from 0.3755 to 0.0144 and NLL from 0.7350 to 0.3130. Synthetic data, "
              "which become underconfident already at $\\lambda=0$ (confidence 75.8% versus 92.7% accuracy at "
              "20%), show the same sharpening effect: ECE drops from 0.1746 to 0.0101 at 20% and from 0.2413 to "
              "0.0241 at 40% under $T_{\\mathrm{NLL}}$.")
    para(doc, "Breast cancer behaves differently because its unregularized noisy models are overconfident "
              "($T_{\\mathrm{NLL}}=2.81$ at 20% and 12.95 at 40% for $\\lambda=0$). Weight decay raises accuracy "
              "and NLL and eventually makes the 20%-noise model nearly calibrated at $\\lambda=0.01$ "
              "(confidence 83.1% versus 84.4% accuracy), while TS still improves NLL (0.3696 to 0.2676 at 20% "
              "noise). At 40% noise the selected $\\lambda$ is $10^{-1}$; one of five seeds collapses to a "
              "near-constant predictor (logit standard deviation 0.006), validation NLL is almost flat for that "
              "seed, and its fitted temperature hits the upper bound. The resulting average temperature is "
              "therefore not meaningful and should be interpreted with that caveat, although the direction is "
              "clear: after weight decay the remaining calibration error is underconfidence, and sharpening "
              "reduces mean ECE from 0.2096 to 0.0465.")
    para(doc, "Under label noise, therefore, weight decay and TS are complements rather than substitutes. WD "
              "prevents the network from memorizing corrupted labels, at the cost of hedging its predictions; "
              "TS then restores the appropriate confidence scale. Over all 240 non-degenerate noisy runs with "
              "$\\lambda\\leq0.03$, $T_{\\mathrm{NLL}}$ improves NLL in 212 (88%), ECE in 193 (80%), and both in "
              "190 (79%); the full adversarial pattern of breast cancer at zero noise is much weaker here.")
    table_noise(doc)
    figure(doc, FIG / "fig4_noise.png", 3.30,
           "Test ECE under symmetric training-label noise for the MLP. $\\lambda^\\star$ is selected per seed "
           "by validation NLL. Dotted: no weight decay. Solid: weight decay only. Dashed: weight decay followed "
           "by $T_{\\mathrm{NLL}}$. The vertical axis is logarithmic. Weight decay trades calibration for "
           "accuracy/NLL on the image datasets, and temperature scaling repairs the resulting underconfidence.", 4)

    # ------------------------------ E ------------------------------------
    figure(doc, FIG / "fig5_size.png", 3.28,
           "Training-set-size sweep on synthetic two-moons data (five seeds). (a) Test NLL and (b) test ECE "
           "versus $\\lambda$ for selected sizes. (c) Test NLL of four strategies: no weight decay, no weight "
           "decay with $T_{\\mathrm{NLL}}$, validation-NLL-selected weight decay, and the latter followed by "
           "$T_{\\mathrm{NLL}}$. The optimal $\\lambda$ shrinks as data grow, and the benefit of temperature "
           "scaling at $\\lambda=0$ is largest when data are scarce.", 5)
    h2(doc, "E", "Data Scarcity and the Shrinking Optimal Weight Decay")
    para(doc, "Fig. 5 examines the two-moons problem as the training set grows from 50 to 3,200 examples. At "
              "$n=50$, the unregularized MLP is severely overconfident: mean confidence is 97.7% while accuracy "
              "is 88.8%, producing NLL 0.9365 and ECE 0.0893. Adding $\\lambda=10^{-2}$ raises accuracy to 90.8%, "
              "cuts NLL to 0.2490, and reduces ECE to 0.0265. At $n=100$ and $n=200$, the best $\\lambda$ is "
              "still $10^{-2}$; from $n=400$ onward it moves to $3\\times10^{-3}$ and below. Validation-NLL "
              "selection chooses mean $\\lambda$ values of 0.0140, 0.0100, 0.0086, 0.0030, 0.0021, 0.0016, and "
              "0.0003 for $n=50,\\ldots,3{,}200$, while mean test NLL at the selected models falls from 0.2357 "
              "to 0.1799, 0.1709, 0.1576, 0.1539, 0.1499, and 0.1467. The unregularized model at $n=3{,}200$ "
              "already achieves NLL 0.1470 and ECE 0.0078, so weight decay offers essentially nothing.")
    para(doc, "ECE selection again prefers less regularization than NLL selection: at $n=400$, for example, "
              "mean test ECE is lowest at $\\lambda=10^{-3}$ (0.0089) while NLL is lowest at $3\\times10^{-3}$ "
              "(0.1576). The gap narrows as $n$ grows. Temperature scaling is most valuable in the data-poor "
              "regime: at $\\lambda=0$ and $n=50$, $T_{\\mathrm{NLL}}$ averages 6.50 and reduces test NLL from "
              "0.9365 to 0.3095 and ECE from 0.0893 to 0.0496, recovering a large part of what weight decay "
              "achieves. Once the validation-selected weight decay is applied, TS adds only 0.0032 NLL at "
              "$n=50$ (0.2357 to 0.2325) but still lowers ECE from 0.0198 to 0.0116; at $n=3{,}200$ it adds "
              "0.0004 NLL and lowers ECE from 0.0092 to 0.0067. Thus TS can partially substitute for weight "
              "decay when data are scarce, while the two remain complementary for calibration.")
    # ------------------------------ F ------------------------------------
    h2(doc, "F", "Answers to the Research Questions")
    para(doc, "**RQ1:** Weight decay improves accuracy and proper losses up to a dataset-dependent strength, "
              "but ECE usually prefers a smaller $\\lambda$. Selecting $\\lambda$ by validation accuracy alone "
              "is unreliable on small validation sets; selecting by validation NLL or ECE is more stable but "
              "optimizes different endpoints. **RQ2:** TS is not uniformly beneficial. It moves from softening "
              "at small $\\lambda$ to sharpening at large $\\lambda$, and an NLL-fitted temperature improves NLL "
              "in 77% of operational MLP runs but ECE in only 64%; in 16% it improves NLL while worsening ECE. "
              "**RQ3:** Label noise makes weight decay essential for accuracy/NLL and turns TS into a reliable "
              "sharpening correction for the resulting underconfidence; data scarcity enlarges the useful "
              "weight-decay range and the benefit of TS at $\\lambda=0$, while at large $n$ both effects vanish. "
              "**RQ4:** Metric-matched temperatures help—$T_{\\mathrm{ECE}}$ achieves the lowest average ECE and "
              "ACE on MLP runs, and $T_{\\mathrm{NLL}}$ the lowest NLL—but no single post-hoc scalar reconciles "
              "all criteria on every dataset or run.")

    # =====================================================================
    # VI. DISCUSSION
    # =====================================================================
    h1(doc, "VI", "Discussion and Limitations")
    h2(doc, "A", "Implications for Practice")
    para(doc, "The practical message is not that weight decay or temperature scaling should be abandoned. "
              "Moderate weight decay is indispensable for proper losses and accuracy in small or noisy "
              "training regimes, and TS is an inexpensive, accuracy-preserving improvement when its objective "
              "is chosen deliberately. The message is that calibration is a vector of properties, not a single "
              "number. A model can have low ECE because it is accurate and appropriately confident, or because "
              "it is underfit and uniformly uncertain; both cases appear in our tables. Any claim that a method "
              "“improves calibration” should therefore state the metric, the validation protocol, and the "
              "accuracy/proper-loss context.")
    para(doc, "Three concrete recommendations follow. First, when weight decay is tuned, select it by a "
              "validation criterion related to the deployment target: validation ECE or ACE if reliability "
              "diagrams are the goal, validation NLL or Brier if probabilistic forecasts are the goal. Do not "
              "assume that the accuracy-optimal $\\lambda$ is calibration-optimal; on small validation sets it "
              "can even select severely over-regularized models. Second, after training, fit and report a "
              "temperature that matches the metric of interest. $T_{\\mathrm{NLL}}$ is appropriate when NLL is "
              "the loss of a downstream decision problem; when the deliverable is ECE or a reliability "
              "diagram, $T_{\\mathrm{ECE}}$ (with NLL tie-breaking) avoids the over-softening produced by "
              "likelihood-optimal temperatures. Third, monitor the confidence gap before and after "
              "regularization. A negative gap (underconfidence) calls for sharpening and often follows strong "
              "weight decay or noisy labels; a positive gap calls for softening, but the magnitude of the "
              "correction should be validated because small calibration sets can make the fitted temperature "
              "too aggressive.")
    para(doc, "The noise results also suggest a useful diagnostic protocol for noisy-label learning. Evaluate "
              "weight decay and temperature scaling jointly rather than separately: weight decay can improve "
              "accuracy by 8–16 pp while temporarily increasing ECE, and TS can then reduce ECE by an order of "
              "magnitude without touching the decision rule. Reporting only the post-WD ECE would wrongly "
              "suggest that weight decay harmed calibration; reporting only accuracy would miss the remaining "
              "underconfidence.")

    h2(doc, "B", "Threats to Validity and Future Work")
    para(doc, "Our study has several limitations. First, the models are deliberately modest: a two-hidden-layer "
              "ReLU MLP and multinomial logistic regression. Modern convolutional and transformer classifiers "
              "may exhibit different temperature and weight-decay interactions, especially when batch "
              "normalization, data augmentation, or adaptive optimizers are involved. Second, the datasets are "
              "small or standard pedagogic benchmarks; the synthetic and repeated-split experiments control "
              "the distribution, but they do not establish behavior under real distribution shift. Third, "
              "five seeds on MNIST give limited power for small effects, and the bootstrap intervals for "
              "paired differences inherit that limitation. Fourth, ECE and its variants depend on binning; we "
              "report ACE, class-wise ECE, and RMS calibration error as checks, but all are sample estimates "
              "and can be noisy on small validation sets. Fifth, the weight decay is explicit $\\ell_2$ "
              "penalization in SGD with momentum, not decoupled weight decay in an adaptive optimizer; the "
              "quantitative mapping from $\\lambda$ to $T$ may differ for other optimizers. Sixth, our label "
              "noise is symmetric and uniform across classes; structured or instance-dependent noise may "
              "produce different confidence biases. Finally, $T_{\\mathrm{ECE}}$ is fitted by grid search and "
              "is itself a non-convex, discontinuous objective; better continuous surrogates for calibration "
              "could reduce its variance.")
    para(doc, "These limitations suggest several directions. It would be useful to repeat the design with "
              "modern architectures and larger benchmarks, to compare weight decay with dropout, label "
              "smoothing, mixup, and early stopping under the same metric-resolved protocol, and to study "
              "decoupled weight decay and adaptive optimizers. A theory linking the curvature of the loss, "
              "the parameter-to-logit Jacobian, and the optimal temperature would help predict when "
              "regularization leaves a model over- or underconfident. Finally, decision-theoretic evaluations "
              "that map probabilities to actions would show when metric-matched scaling translates into "
              "better outcomes rather than merely different scores.")

    # =====================================================================
    # VII. CONCLUSION
    # =====================================================================
    h1(doc, "VII", "Conclusion")
    para(doc, "We presented a controlled, metric-resolved study of weight decay and temperature scaling for "
              "neural classifiers. Across 1,100 trained models and 3,300 validation-fitted temperatures on four "
              "datasets, the two interventions were neither interchangeable nor uniformly beneficial. Weight "
              "decay improved accuracy and proper losses when used at moderate strength, but its optimal "
              "strength depended on the criterion: ECE generally preferred less regularization than NLL or "
              "accuracy. Temperature scaling preserved accuracy yet could improve NLL while worsening ECE and "
              "Brier, because NLL-optimal softening can over-soften accurate or already underconfident models. "
              "The direction of scaling reversed with weight decay—softening unregularized models and "
              "sharpening strongly regularized ones—and under symmetric label noise the two methods became "
              "complements: weight decay protected accuracy and NLL, while temperature scaling repaired the "
              "resulting underconfidence. Choosing the post-hoc objective to match the reported metric "
              "resolved part of the disagreement, with $T_{\\mathrm{ECE}}$ achieving the best average ECE and "
              "$T_{\\mathrm{NLL}}$ the best NLL. Calibration claims should therefore be metric-specific, "
              "validated on held-out data, and accompanied by accuracy and a proper loss. All code, saved "
              "logits, and scripts that reproduce every number, table, and figure are included with this "
              "manuscript.")

    # =====================================================================
    # REFERENCES
    # =====================================================================
    h1(doc, "", "References")
    for i, ref in enumerate(REFERENCES, 1):
        reference(doc, i, ref)
