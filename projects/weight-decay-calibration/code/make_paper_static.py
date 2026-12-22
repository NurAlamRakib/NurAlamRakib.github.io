"""Build the IEEE-style manuscript (DOCX) from the saved result files."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from docx_utils import (add_abstract, add_title_block, equation, figure, h1, h2, item, new_document,
                        para, reference, start_two_columns, table)
from references import REFERENCES

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "figures"
OUT = ROOT / "paper" / "IEEE_Paper_Weight_Decay_Calibration_NUIST.docx"

TITLE = ("Shrinking or Softening? Metric-Dependent Calibration Effects of Weight Decay "
         "and Temperature Scaling in Neural Classifiers")
AUTHOR = "Nur Alam Rakib"
AFFIL = ("Department of Computer Science and Technology, Nanjing University of Information Science "
         "and Technology")
EMAIL = "nuralamrakib39@gmail.com"
FOOTNOTE = (f"Nur Alam Rakib is with the Department of Computer Science and Technology, Nanjing University "
            f"of Information Science and Technology, Nanjing 210044, China.\nE-mail: {EMAIL}")
INDEX_TERMS = ("Calibration, cross-entropy, neural networks, proper scoring rules, regularization, "
               "reliability diagrams, temperature scaling, weight decay.")


# ---------------------------------------------------------------------------
# formatting helpers
# ---------------------------------------------------------------------------

def pct(x, d=1):
    return f"{100*x:.{d}f}"


def num(x, d=4):
    return f"{x:.{d}f}"


def lamfmt(x):
    if abs(x) < 1e-12:
        return "0"
    if abs(x) < 1e-3:
        return f"{x:.4f}"
    return f"{x:.3f}".rstrip("0").rstrip(".")


def get_summary(model, ds, rule):
    df = pd.read_csv(RES / f"selected_{model}_summary.csv")
    return df[(df["dataset"] == ds) & (df["selection"] == rule)].iloc[0]


# ---------------------------------------------------------------------------
# front matter and static sections
# ---------------------------------------------------------------------------

def add_front_and_static(doc, abstract):
    add_title_block(doc, TITLE, AUTHOR, AFFIL)
    start_two_columns(doc)
    add_abstract(doc, abstract, INDEX_TERMS, FOOTNOTE, footnote_spacer_pt=140)

    # ---------------- I. INTRODUCTION ----------------
    h1(doc, "I", "Introduction")
    para(doc, "Probabilistic classification underpins decision making in medicine, autonomous systems, and "
              "scientific prediction. A model that outputs $p(y=k\\mid x)$ promises more than a class label: it "
              "claims how much confidence is warranted. A classifier is calibrated when, among observations "
              "receiving confidence $c$, the correct-class frequency is approximately $c$ [1], [8], [19]. The "
              "importance of this property has produced a large family of diagnostics, including negative "
              "log-likelihood (NLL), the Brier score, and binned expected calibration error (ECE) [5], [13], "
              "[20], [21]. These quantities are not interchangeable: NLL and Brier are strictly proper scoring "
              "rules, whereas ECE is a diagnostic built from finite bins and is not proper [17], [18].")
    para(doc, "Two simple interventions are routinely expected to improve calibration. Weight decay (WD) adds a "
              "penalty on parameter magnitude to the training objective [23], [29], [30]; temperature scaling "
              "(TS) divides the logits of a trained model by a scalar fitted on validation data [1], [4]. Guo "
              "et al. [1] observed that stronger WD can improve ECE, sometimes well past the point of optimal "
              "accuracy, and that TS is a remarkably effective post-hoc fix. Subsequent work complicates this "
              "picture. Wang et al. [11] argue that overconfidence need not hurt final calibration once post-hoc "
              "scaling is allowed, and Wang and Zhang [12] report that over-compressed representations from "
              "strong regularization can become harder to recalibrate. These findings are difficult to reconcile "
              "because “calibration” is often summarized by ECE alone, even though accuracy, NLL, Brier, and ECE "
              "can rank the same models differently.")
    para(doc, "This paper treats that metric dependence as the object of study rather than as a nuisance. We "
              "compare parameter-space shrinkage (WD) with function-space rescaling (TS) across controlled "
              "regimes and ask whether they improve the same notion of calibration. A small example makes the "
              "tension concrete. Take 99 correctly classified examples with margin $z=4$ and one misclassified "
              "example with margin $z=12$. Accuracy is 0.99 and TS leaves it unchanged. The NLL-optimal "
              "temperature ($T=1.15$) improves NLL from 0.1380 to 0.1344 but raises ECE from 0.0078 to 0.0200 "
              "and the Brier score from 0.0103 to 0.0109. The ECE-optimal temperature ($T=0.87$) reduces ECE to "
              "virtually zero at a higher NLL of 0.1475. One scalar cannot be optimal for every criterion, and a "
              "post-hoc method described as calibration can move different criteria in opposite directions.")
    para(doc, "We organize the study around four research questions. **RQ1:** How does the weight-decay strength "
              "$\\lambda$ affect accuracy, NLL, Brier, and ECE, and do these criteria select the same $\\lambda$? "
              "**RQ2:** Does TS improve all criteria, and how does its effect depend on $\\lambda$? **RQ3:** How "
              "do training-label noise and training-set size change the answer? **RQ4:** Can choosing the "
              "post-hoc temperature to match the evaluation metric reconcile the criteria?")
    para(doc, "We answer these questions with 1,100 trained classifiers and 3,300 validation-fitted temperatures "
              "(three per model). The study covers two model families (a two-hidden-layer ReLU MLP and "
              "multinomial logistic regression), four datasets (synthetic two-moons data, Breast Cancer "
              "Wisconsin, Optical Digits, and MNIST), eight values of $\\lambda$, repeated seeds, symmetric "
              "training-label noise, and a sweep over training-set size. Weight decay is selected using only "
              "validation data, and test data are used once for reporting. Our contributions are as follows.")
    item(doc, "1)", "**Metric-resolved regularization selection.** We show that weight decay selected by "
                     "validation accuracy or validation NLL can be clearly miscalibrated on test data, and that "
                     "ECE often prefers a different, usually smaller, $\\lambda$ than accuracy or NLL. On digits "
                     "and MNIST, selecting $\\lambda$ by validation ECE instead of validation NLL lowers test ECE "
                     "without changing accuracy; on breast cancer the accuracy-selected model is markedly less "
                     "reliable than the NLL-selected one.")
    item(doc, "2)", "**A reversal in the direction of temperature scaling.** Unregularized models are typically "
                     "overconfident and are improved by softening ($T>1$). Strongly regularized models—and, most "
                     "strikingly, models trained with noisy labels—are underconfident, so the same procedure "
                     "must sharpen ($T<1$). We quantify how often NLL-optimal TS helps NLL while hurting ECE, "
                     "and show that the conflict is systematic rather than anecdotal.")
    item(doc, "3)", "**Metric-matched temperature scaling.** Fitting $T$ under the metric that will be reported "
                     "resolves much of the conflict: $T_{\\mathrm{Brier}}$ and $T_{\\mathrm{ECE}}$ improve their "
                     "own criteria more than $T_{\\mathrm{NLL}}$ does, often at a modest NLL cost. Reliability "
                     "diagrams make the difference visible and show cases where the NLL-optimal temperature "
                     "over-softens an already accurate model.")
    item(doc, "4)", "**Noise and data-scarcity regimes.** Under 20–40% symmetric training-label noise, WD "
                     "substantially improves accuracy and NLL by limiting memorization of corrupted labels, and "
                     "TS then repairs the resulting underconfidence. In a training-size sweep on two-moons data, "
                     "the optimal $\\lambda$ shrinks as data grow; at the largest sample size, no weight decay "
                     "is best.")
    para(doc, "The remainder of the article is organized as follows. Section II reviews related work. Section III "
              "develops the analytical framing. Section IV describes the experimental protocol, Section V "
              "reports results, Section VI discusses implications and threats to validity, and Section VII "
              "concludes. Code, saved logits, and scripts that regenerate every table and figure accompany the "
              "manuscript.")

    # ---------------- II. RELATED WORK ----------------
    h1(doc, "II", "Related Work")
    h2(doc, "A", "Calibration and Its Diagnostics")
    para(doc, "Calibration has a long history in forecasting and statistics [19], [22]. Early machine-learning "
              "work transformed classifier scores into probabilities using Platt scaling, histogram binning, "
              "isotonic regression, and beta calibration [2]–[6]. Multiclass extensions include Dirichlet "
              "calibration [7], and recent surveys organize the large space of definitions and estimators [8]. "
              "NLL and the Brier score are strictly proper: they are minimized in expectation by the true "
              "conditional probabilities [20], [21]. ECE instead averages absolute gaps between accuracy and "
              "confidence within hand-chosen bins [5], [13]; it is easy to report, but discontinuous, "
              "sample-dependent, and not proper [15]–[18].")
    para(doc, "The modern debate began with Guo et al. [1], who found that deeper and wider networks had become "
              "more miscalibrated than older architectures and that temperature scaling was a strong, simple "
              "post-hoc baseline. TS has since been extended to vector and matrix scaling, Dirichlet calibration, "
              "and applications such as pre-trained language models [7], [40]. At the same time, calibration "
              "under dataset shift is far from solved [9], [10], and several papers document that overconfidence "
              "can be benign if a post-hoc calibrator is applied [11], while aggressive representation "
              "compression can make models harder to recalibrate [12]. Our experiments isolate the interaction "
              "between these two effects in a setting where optimization, data, and evaluation are fully under "
              "control.")
    h2(doc, "B", "Regularization, Shrinkage, and Post-Hoc Scaling")
    para(doc, "Weight decay is among the oldest regularization devices in neural-network training [23], [41] and "
              "remains standard in modern optimizers [24]. Its classical interpretation is a complexity penalty "
              "on parameter magnitude [29], [30], but in deep networks it also changes optimization dynamics, "
              "effective learning rates, and the geometry of learned representations [25]–[28]. For ReLU "
              "networks, positive rescaling of one hidden layer compensated by the next leaves the function "
              "unchanged, so a penalty on parameter norm is not identical to a penalty on functional "
              "complexity [26], [27]. Even for linear softmax models, a penalty on weights affects classes and "
              "examples unevenly.")
    para(doc, "Guo et al. [1] reported that stronger weight decay improves ECE and observed that calibration and "
              "accuracy are not optimized by the same setting. Wang et al. [11] showed that training-time "
              "regularizers mostly align average confidence with accuracy and cannot achieve fine-grained "
              "calibration; in their experiments, standard training followed by post-hoc scaling was preferable "
              "to relying on regularization alone. Alternative training objectives such as focal loss [31] also "
              "target overconfidence. Our work is complementary: instead of proposing another regularizer, we "
              "measure what existing WD and TS actually do to four criteria that are often conflated, and we "
              "identify when their objectives agree or conflict.")
    h2(doc, "C", "Positioning")
    para(doc, "Three features distinguish this study. First, we treat accuracy, NLL, Brier, ECE, and class-wise "
              "ECE as separate endpoints and report their disagreements instead of choosing one as “the” "
              "calibration measure. Second, every $\\lambda$ is selected on validation data for a stated "
              "criterion, which makes the comparison operational rather than oracle-based. Third, we include two "
              "model families, label noise, and data scarcity to separate phenomena that are specific to "
              "overparameterized networks from those that already appear in convex logistic regression.")

    # ---------------- III. PROBLEM SETUP AND ANALYSIS ----------------
    h1(doc, "III", "Problem Setup and Analysis")
    h2(doc, "A", "Regularized Empirical Risk")
    para(doc, "Let $\\mathcal{D}=\\{(x_i,y_i)\\}_{i=1}^{n}$ be a training set with inputs $x_i\\in\\mathbb{R}^{d}$ "
              "and labels $y_i\\in\\{1,\\ldots,K\\}$. A network with $L$ weight matrices produces logits "
              "$z_i=f(x_i;\\theta)\\in\\mathbb{R}^{K}$ and probabilities")
    equation(doc, r"p_{ik}=\frac{\exp(z_{ik})}{\sum_{j=1}^{K}\exp(z_{ij})},\qquad k=1,\ldots,K.", 1)
    para(doc, "For a one-hot target vector $y_i$, the pointwise cross-entropy loss is")
    equation(doc, r"\ell_{\mathrm{CE}}(f(x_i;\theta),y_i)=-\sum_{k=1}^{K}\mathbf{1}[y_i=k]\log p_{ik},", 2)
    para(doc, "Let $\\Phi(\\theta)=\\frac{1}{2}\\sum_{l=1}^{L}\\|W^{(l)}\\|_{F}^{2}$ denote the weight penalty. "
              "The $\\ell_2$-regularized training objective minimizes")
    equation(doc, r"\mathcal{L}_{\lambda}(\theta)=\frac{1}{n}\sum_{i=1}^{n}\ell_{\mathrm{CE}}(f(x_i;\theta),y_i)+\lambda\,\Phi(\theta),", 3)
    para(doc, "Here $\\lambda\\geq 0$ controls the strength of weight decay. Biases are not penalized. This is "
              "the standard regularized empirical-risk formulation [34]. For the linear baseline, "
              "$f(x;\\theta)=Wx+b$; for the MLP, two ReLU hidden layers map $x$ to the logits. The population "
              "goal is to predict well on unseen data drawn from the same distribution, not to minimize "
              "training loss. Training updates weight matrices with the gradient of (3), i.e., the ordinary "
              "data gradient plus $\\lambda W^{(l)}$ [32]. All $\\lambda$ values are compared under the same "
              "architecture, initialization distribution, optimizer, and optimization budget.")

    h2(doc, "B", "Temperature Scaling and Metric-Specific Optima")
    para(doc, "Given a trained model with logits $z_i$ and $T>0$, temperature scaling replaces the softmax input by "
              "$z_i/T$:")
    equation(doc, r"p_{ik}(T)=\frac{\exp(z_{ik}/T)}{\sum_{j=1}^{K}\exp(z_{ij}/T)}.", 4)
    para(doc, "Because $u\\mapsto u/T$ is strictly increasing for every $T>0$, the ranking of classes is unchanged "
              "and accuracy is invariant to $T$. The single parameter $T$ is fitted on validation data and then "
              "applied unchanged to test data. Let $\\beta=1/T$. The validation NLL as a function of $\\beta$ is")
    equation(doc, r"\mathcal{L}_{\mathrm{NLL}}^{\mathrm{val}}(\beta)=\frac{1}{m}\sum_{i=1}^{m}\log\sum_{k=1}^{K}e^{\beta z_{ik}}-\frac{\beta}{m}\sum_{i=1}^{m}z_{i,y_{i}},", 5)
    para(doc, "which is convex: each term is a log-sum-exp of affine functions of $\\beta$ minus a linear term [35]. Its "
              "second derivative is the variance of $z_{i,\\hat{y}}$ under the softmax distribution, so it is "
              "strictly convex whenever the logits of an example are not all equal. The NLL-optimal temperature is "
              "therefore")
    equation(doc, r"T_{\mathrm{NLL}}=\underset{T>0}{\operatorname{argmin}}\;\mathcal{L}_{\mathrm{NLL}}^{\mathrm{val}}(1/T).", 6)
    para(doc, "We also define $T_{\\mathrm{Brier}}$ and $T_{\\mathrm{ECE}}$ by minimizing the validation Brier score "
              "and validation ECE, respectively. Unlike NLL, neither objective is convex in $T$; ECE is "
              "non-convex and discontinuous at bin boundaries because bin membership changes discretely. We "
              "compute them by deterministic grid search "
              "(Section IV). When $T>1$, the transformation is called **softening**; when $T<1$, it is called "
              "**sharpening**.")

    h2(doc, "C", "Why Calibration Criteria Disagree")
    para(doc, "For a held-out set of $m$ examples, let $\\mathrm{conf}_i=\\max_k p_{ik}$ and let "
              "$\\mathrm{acc}$ denote classification accuracy. With $B$ equal-width confidence bins $B_b$, ECE and "
              "the Brier score are")
    equation(doc, r"\mathrm{ECE}=\sum_{b=1}^{B}\frac{|B_b|}{m}\big|\mathrm{acc}(B_b)-\mathrm{conf}(B_b)\big|,", 7)
    equation(doc, r"\mathrm{Brier}=\frac{1}{m}\sum_{i=1}^{m}\sum_{k=1}^{K}\big(p_{ik}-\mathbf{1}[y_i=k]\big)^2.", 8)
    para(doc, "NLL and Brier evaluate the full probability vector against the outcome and are minimized in "
              "expectation by the true conditional distribution. ECE only asks whether average confidence and "
              "average accuracy agree inside bins. Two consequences follow. First, ECE can be zero for an "
              "uninformative model: on balanced binary data, the constant prediction $p=(1/2,1/2)$ has accuracy "
              "$1/2$, confidence $1/2$, ECE $0$, and NLL $\\log 2$. Thus low ECE is not evidence of a useful "
              "classifier; it must be read together with accuracy and a proper loss. Second, NLL reacts strongly "
              "to rare but confident errors, whereas ECE averages over bins. A single temperature that protects "
              "NLL against a few high-margin mistakes can therefore make the bulk of correct predictions "
              "underconfident and increase ECE. The 99-versus-1 example in Section I is an instance: NLL and ECE "
              "prefer opposite directions of scaling, and Brier prefers further sharpening.")

    h2(doc, "D", "Weight Decay Is Not a Temperature")
    para(doc, "For a linear softmax model, temperature scaling acts on the logit field as")
    equation(doc, r"\frac{z_i}{T}=\Big(\frac{W}{T}\Big)x_i+\frac{b}{T}.", 9)
    para(doc, "Thus TS rescales every row of $W$ and the bias by the same positive factor and leaves the decision "
              "rule untouched. The solution of the weight-decay objective (3), by contrast, satisfies the "
              "stationarity condition $\\nabla_W\\mathcal{L}_{\\mathrm{CE}}+\\lambda W=0$ only at the optimum; "
              "the penalty changes the direction of the weights whenever the data gradient is not parallel to "
              "$W$, and the unpenalized bias does not shrink at the same rate. Consequently $W_\\lambda/T$ and "
              "$b_\\lambda/T$ generally differ from the weights and bias selected by $\\lambda$. In the MLP, the "
              "difference is larger because hidden representations and logits co-adapt during training. Even if "
              "two procedures happened to match at one $\\lambda$, WD would still change the decision boundary "
              "and accuracy, whereas TS cannot. This structural distinction motivates evaluating both "
              "procedures under the same metrics and checking whether they act as substitutes or complements.")

    # ---------------- IV. EXPERIMENTAL PROTOCOL ----------------
    h1(doc, "IV", "Experimental Protocol")
    h2(doc, "A", "Datasets and Splits")
    para(doc, "We use four datasets that span nonlinear synthetic geometry, small tabular medical data, "
              "small-image multiclass data, and a standard large handwritten-digit benchmark. **Synthetic "
              "(two-moons)** data have two features and two interleaving crescent classes with label noise 0.25; "
              "each training subset is drawn from a 4,000-example pool, and validation (1,000) and test (3,000) "
              "examples are generated independently. **Breast Cancer Wisconsin** contains 569 observations with "
              "30 cell-nucleus features and two classes [37]; each seed uses a stratified 60/20/20 split. "
              "**Optical Digits** contains 1,797 8\u00d78 images of ten handwritten digits with 64 features [38]; "
              "we use the same 60/20/20 scheme. **MNIST** contains 70,000 28\u00d728 images of ten digits [39]; we "
              "use 50,000 training images, 10,000 validation images sampled from the official training set, and "
              "the official 10,000-image test set [33]. Features are standardized with training-set mean and "
              "standard deviation only using scikit-learn [36].")
    table(doc, "I", "Datasets and split sizes used in the main experiments.", [
              ["Dataset", "Type", "Train / Val / Test", "$d$", "$K$", "Epochs"],
          ], [
              ["Synthetic", "2D binary", "800 / 1,000 / 3,000", "2", "2", "200"],
              ["Breast", "Tabular binary", "341 / 114 / 114", "30", "2", "200"],
              ["Digits", "Image, 10-class", "1,078 / 359 / 360", "64", "10", "200"],
              ["MNIST", "Image, 10-class", "50,000 / 10,000 / 10,000", "784", "10", "25"],
          ], [0.62, 0.68, 0.96, 0.26, 0.24, 0.42], font_size=7.2)
    para(doc, "Table I lists the main splits. The synthetic and breast/digits splits are repeated for each seed; "
              "MNIST uses a seed-specific 50k/10k training/validation partition of the official training set but "
              "the same test set. A separate 12,000/3,000/10,000 MNIST partition is used in the noise experiment "
              "to keep its grid tractable.")

    h2(doc, "B", "Models and Optimization")
    para(doc, "The MLP has two fully connected ReLU hidden layers of width 64 and a softmax output layer; for "
              "MNIST this is about 55k trainable parameters. We initialize weights with He-normal scaling and "
              "biases at zero, and train with mini-batch stochastic gradient descent (momentum 0.9, batch 128, "
              "initial learning rate 0.05, cosine decay to 1% of the initial rate). Training runs for 200 epochs "
              "on synthetic, breast, and digits, 25 epochs on full MNIST, and 20 epochs on the MNIST noise subset. "
              "Weight decay is added explicitly to each weight gradient as in (3); biases are never decayed. "
              "The linear baseline is multinomial logistic regression trained by full-batch L-BFGS-B with "
              "analytic gradients on synthetic, breast, and digits. Each seed fixes the data split, "
              "initialization, and batch order for all $\\lambda$ values, so $\\lambda$ comparisons are paired.")
    para(doc, "The main grid is $\\lambda\\in\\{0,10^{-4},3\\times10^{-4},10^{-3},3\\times10^{-3},10^{-2},"
              "3\\times10^{-2},10^{-1}\\}$. We deliberately include values on both sides of the accuracy optimum "
              "to expose over-regularization. Synthetic, breast, and digits use ten seeds; MNIST uses five. "
              "No early stopping, dropout, data augmentation, normalization layer, or learning-rate tuning per "
              "$\\lambda$ is used, so differences are attributable to the regularized objective rather than to "
              "confounded model-selection tricks.")

    h2(doc, "C", "Post-Hoc Temperature Fitting")
    para(doc, "For every trained classifier we fit three temperatures on its validation logits: $T_{\\mathrm{NLL}}$ "
              "by bounded scalar optimization over $T\\in[0.05,100]$, $T_{\\mathrm{Brier}}$ by deterministic grid "
              "search over the same range (351 log-spaced points), and $T_{\\mathrm{ECE}}$ by a 501-point grid over "
              "$T\\in[0.2,20]$; both grids are followed by local refinement. Bounds accommodate both extreme "
              "overconfidence and near-constant predictors. When several temperatures attain the same minimum validation ECE, we "
              "break ties by the lowest validation NLL; this avoids selecting an arbitrarily large temperature "
              "when the ECE landscape is flat. Each fitted $T$ is then applied to the test logits. We report test "
              "accuracy, NLL, Brier, top-label ECE with $B=15$ equal-width bins, class-wise (macro) ECE, adaptive "
              "ECE (ACE, equal-mass bins), RMS calibration error, and maximum calibration error. Accuracy and "
              "class predictions are unchanged by positive scaling.")

    h2(doc, "D", "Validation-Based Selection and Statistical Analysis")
    para(doc, "For each dataset and seed we select $\\lambda$ using validation data only, under four rules: "
              "highest validation accuracy (ties broken by lowest validation NLL), lowest validation NLL, lowest "
              "validation ECE, and lowest validation Brier. We additionally record the choice of a fifth rule "
              "based on validation ACE when discussing metric robustness. A selected model is then evaluated "
              "once on the untouched test set. This design answers a practical question—what test performance "
              "results if a practitioner tunes weight decay for criterion $C$?—without leaking test information. "
              "All reported values are means over seeds unless stated otherwise. For paired comparisons (e.g., "
              "validation-NLL selection versus validation-ECE selection on the same seed), we report mean "
              "differences, paired two-sided $t$-test $p$-values, and 95% percentile bootstrap confidence "
              "intervals with 20,000 resamples. Because MNIST has five seeds, its tests have limited power; we "
              "therefore emphasize effect sizes and consistency across datasets rather than isolated $p$-values.")

    h2(doc, "E", "Noise and Data-Size Stress Tests")
    para(doc, "The noise experiment corrupts training labels only: each training label is replaced, with "
              "probability $\\eta\\in\\{0,0.2,0.4\\}$, by a uniformly chosen different class. Validation and test "
              "labels remain clean. We use five seeds, five values $\\lambda\\in\\{0,10^{-4},10^{-3},10^{-2},"
              "10^{-1}\\}$, and the same MLP architecture and optimizer. For MNIST, the 12k/3k/10k subset is used "
              "with 20 epochs. The size experiment uses two-moons data with training sizes $n\\in\\{50,100,200,"
              "400,800,1,600,3,200\\}$, validation 1,500, and test 5,000. To keep optimization comparable, every "
              "size is trained for a fixed 1,400 SGD steps with batch size 32 for $n\\leq128$, 64 for "
              "$n\\leq512$, and 128 otherwise, and a cosine schedule over those steps. Each size uses the same "
              "eight-value $\\lambda$ grid and five seeds. Together the four grids comprise 1,100 training runs "
              "and 3,300 validation-fitted temperature scalings.")


# Results, tables, figures, discussion, and references are assembled by make_paper_results.py.
