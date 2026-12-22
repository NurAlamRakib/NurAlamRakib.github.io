"""Export the generated DOCX to PDF with Microsoft Word (Windows)."""
from __future__ import annotations

import sys
from pathlib import Path

import pythoncom
import win32com.client


def export(docx_path: Path, pdf_path: Path):
    pythoncom.CoInitialize()
    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    try:
        doc = word.Documents.Open(str(docx_path.resolve()), ReadOnly=False)
        # Ensure fields (headers, page numbers) are updated before exporting.
        try:
            doc.Fields.Update()
            for sec in doc.Sections:
                sec.Headers(1).Range.Fields.Update()
        except Exception:
            pass
        doc.ExportAsFixedFormat(str(pdf_path.resolve()), 17)  # wdExportFormatPDF
        doc.Close(False)
    finally:
        word.Quit()
        pythoncom.CoUninitialize()


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "paper" / "IEEE_Paper_Weight_Decay_Calibration_NUIST.docx"
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_suffix(".pdf")
    export(src, dst)
    # Word does not always carry over core properties; stamp them with PyMuPDF.
    try:
        import fitz
        doc = fitz.open(str(dst))
        md = doc.metadata
        md.update(title="Shrinking or Softening? Metric-Dependent Calibration Effects of Weight Decay and "
                        "Temperature Scaling in Neural Classifiers",
                  author="Nur Alam Rakib",
                  subject="Classifier calibration, weight decay, temperature scaling, proper scoring rules",
                  keywords="classifier calibration; temperature scaling; weight decay; regularization; "
                           "proper scoring rules; neural networks; reliability diagrams",
                  creator="Nur Alam Rakib")
        doc.set_metadata(md)
        tmp = dst.with_suffix(".meta.pdf")
        doc.save(str(tmp), garbage=3, deflate=True)
        doc.close()
        tmp.replace(dst)
    except Exception as e:
        print("metadata stamp skipped:", e)
    print("exported", dst)
