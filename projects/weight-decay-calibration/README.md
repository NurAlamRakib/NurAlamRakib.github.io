# Shrinking or Softening? Metric-Dependent Calibration Effects of Weight Decay and Temperature Scaling in Neural Classifiers

**Author:** Nur Alam Rakib  
**Affiliation:** Department of Computer Science and Technology, Nanjing University of Information Science and Technology, Nanjing 210044, China  
**Contact:** nuralamrakib39@gmail.com  
**Status:** Manuscript submitted to *Applied Intelligence* (Springer) on 26 December 2026 — manuscript **APIN-D-26-20828**, under editorial consideration; not yet accepted. The public PDF below is the preprint version. The paper was previously declined by *Neurocomputing* (December 2026), revised, briefly submitted to the *International Journal of Machine Learning and Cybernetics* (withdrawn 26 December 2026), and then submitted to *Applied Intelligence*.

📄 **[Read the paper (PDF)](../../assets/papers/weight-decay-calibration-2026.pdf)**

## Overview

Weight decay during training and temperature scaling after training are both commonly used to improve the reliability of neural-network probabilities. This study shows that their effects depend on which calibration criterion is used — negative log-likelihood (NLL), Brier score, or expected calibration error (ECE) — and on the training regime.

The empirical study covers:

- **1,100 trained classifiers** (MLPs, linear softmax models, noisy-label models, and a data-size sweep)
- **3,300 validation-fitted temperature scalings**
- **Four datasets:** synthetic two-moons, Breast Cancer Wisconsin, Optical Digits, and MNIST
- **Repeated seeds**, validation-only model selection, paired tests, and bootstrap confidence intervals

## Key findings

1. Weight decay selected by validation accuracy or NLL can be clearly miscalibrated; validation ECE usually prefers a smaller weight-decay strength.
2. NLL-optimal temperature scaling reduces NLL in 77% of the operational MLP runs but reduces ECE in only 64%; in 16% it improves NLL while worsening ECE.
3. Temperature scaling reverses direction with weight decay: unregularized models require softening (T > 1), while strongly regularized and noise-trained models require sharpening (T < 1).
4. Under symmetric training-label noise, weight decay protects accuracy/NLL and temperature scaling repairs the resulting underconfidence.
5. Fitting the temperature for the metric being reported helps: T_ECE attains the lowest average ECE and T_NLL the lowest NLL.

## Repository contents

| Path | Contents |
|---|---|
| [`../../assets/papers/weight-decay-calibration-2026.pdf`](../../assets/papers/weight-decay-calibration-2026.pdf) | Full 11-page IEEE-style paper |
| `figures/` | Five 600-dpi figures used in the paper |
| `results/` | Per-run CSV tables, aggregate summaries, paired tests, and analysis logs |
| `code/` | Complete training, metrics, temperature-scaling, analysis, figure, and manuscript code |

The saved per-run logits (~90 MB) and raw MNIST files (~80 MB) are omitted from this website repository to keep it lightweight. The MNIST loader downloads the data automatically when the training code is run.

## Reproducing the experiments

```powershell
cd code
pip install -r requirements.txt

python run_experiments.py --experiment main_mlp --datasets synthetic breast digits
python run_experiments.py --experiment main_mlp --datasets mnist --seed-start 0 --seed-end 5
python run_experiments.py --experiment main_linear --datasets synthetic breast digits
python run_experiments.py --experiment noise_mlp --datasets synthetic breast digits mnist --seed-start 0 --seed-end 5
python run_experiments.py --experiment size_mlp --seed-start 0 --seed-end 5

python analyze_results.py
python extra_stats.py
```

`analyze_results.py` and `extra_stats.py` reproduce every table and statistic in the paper from the saved CSV outputs. `make_figures.py` regenerates the figures; the reliability-diagram panel also uses saved logits if they are present. `make_paper.py` builds the Word manuscript and `export_pdf.py` exports it to PDF with Microsoft Word on Windows.

## License / citation

If you use or discuss this work, please cite:

> N. A. Rakib, "Shrinking or Softening? Metric-Dependent Calibration Effects of Weight Decay and Temperature Scaling in Neural Classifiers," manuscript submitted to *Applied Intelligence*, 2026.
