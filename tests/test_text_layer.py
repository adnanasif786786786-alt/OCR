"""Editor: a PDF page with its own Unicode Urdu text gets that exact text on its line boxes."""
from pathlib import Path

import pypdfium2 as pdfium

from naqsh.model.runtime import load_recognizer
from naqsh.project.store import BookQueue, Project

FX = Path(__file__).parent / "fixtures"
MODEL = FX / "tiny_model"


def _norm(s):
    return " ".join(s.split())


def test_editor_uses_pdf_text_on_line_boxes(tmp_path):
    pdf_path = FX / "urdu_text_layer.pdf"
    p = Project(tmp_path / "proj", create=True)
    p.add_document(pdf_path, "1")
    BookQueue(p, load_recognizer(MODEL), str(MODEL)).run(dpi=200)
    page = p.pages()[0]
    run = p.run_for("own")
    lines = p.page_lines(run, page["id"])
    exact = [l for l in lines if l.get("source") == "pdf-text"]
    assert exact, "the PDF text layer should be used for at least one line"

    pdf = pdfium.PdfDocument(str(pdf_path))
    layer = _norm(pdf[0].get_textpage().get_text_range())
    pdf.close()
    for l in exact:
        assert l["text"] and l["text"] in layer
        assert l["suspicious"] is False
    res = p.result(run, page["id"])
    assert res["existing_text_layer"]["used_as_ocr"] is True
