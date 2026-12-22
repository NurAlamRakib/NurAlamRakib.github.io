"""Assemble and save the complete IEEE-style manuscript."""
from __future__ import annotations

import os
from pathlib import Path

from docx_utils import new_document
from make_paper_results import add_results
from make_paper_static import OUT, add_front_and_static

ABSTRACT = (
    "Calibration—the agreement between predicted probabilities and empirical correctness—is central to "
    "reliable machine learning. Weight decay (WD) during training and temperature scaling (TS) after training "
    "are both widely used to improve it, yet calibration is assessed by several metrics that need not agree. "
    "We present a controlled, metric-resolved study across four datasets, two model families, repeated seeds, "
    "validation-based regularization selection, symmetric label noise, and a training-size sweep. Across 1,100 "
    "trained classifiers and 3,300 validation-fitted temperatures, WD "
    "selected by validation accuracy or NLL differs systematically from WD selected by expected calibration "
    "error (ECE): on MNIST, validation-ECE selection lowers test ECE from 1.01% to 0.37% relative to "
    "NLL-selected WD at the same accuracy, while on breast cancer accuracy-only selection raises ECE by 1.67 "
    "percentage points relative to ECE-selected WD. NLL-optimal TS improves test NLL in 77% of operational "
    "multilayer-perceptron runs but ECE in only 64%; in 16% it improves NLL while worsening ECE by "
    "over-softening rare confident errors. TS direction also reverses with WD: unregularized models are "
    "overconfident and require softening ($T>1$), whereas strongly regularized or noise-trained models are "
    "underconfident and require sharpening ($T<1$). Under 20% symmetric label noise, WD raises MNIST accuracy "
    "from 85.8% to 94.2%, and TS then reduces ECE from 21.5% to 0.9%. Matching the temperature objective to "
    "the metric resolves much of the disagreement: $T_{\\mathrm{ECE}}$ attains the lowest average "
    "ECE and $T_{\\mathrm{NLL}}$ the lowest NLL. Calibration should therefore be reported with accuracy and "
    "proper losses, and both regularization and post-hoc scaling should be tuned for the metric that will be "
    "used."
)


def build():
    doc = new_document()
    cp = doc.core_properties
    cp.title = ("Shrinking or Softening? Metric-Dependent Calibration Effects of Weight Decay and "
                "Temperature Scaling in Neural Classifiers")
    cp.author = "Nur Alam Rakib"
    cp.last_modified_by = "Nur Alam Rakib"
    cp.subject = "Classifier calibration, weight decay, temperature scaling, proper scoring rules"
    cp.keywords = ("classifier calibration; temperature scaling; weight decay; regularization; "
                   "proper scoring rules; neural networks; reliability diagrams")
    cp.comments = "Reproducible IEEE-style manuscript; code and results included in the project folder."
    add_front_and_static(doc, ABSTRACT)
    add_results(doc)
    out = Path(os.environ.get("PAPER_DOCX", str(OUT)))
    out.parent.mkdir(exist_ok=True)
    doc.save(out)
    print("saved", out)


if __name__ == "__main__":
    build()
