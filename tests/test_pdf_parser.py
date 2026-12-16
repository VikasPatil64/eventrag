from types import SimpleNamespace

import pytest

from app.config.settings import Settings, get_settings
from app.ingestion import pdf_parser


def test_load_and_chunk_pdf_missing_file(tmp_path):
    missing = tmp_path / "missing.pdf"
    with pytest.raises(FileNotFoundError):
        pdf_parser.load_and_chunk_pdf(str(missing))


def test_load_and_chunk_pdf_empty_or_image_only(tmp_path, monkeypatch):
    pdf_file = tmp_path / "scanned.pdf"
    pdf_file.write_bytes(b"%PDF-1.4\n")

    class DummyReader:
        def load_data(self, file):
            return [SimpleNamespace(text="   \n ", metadata={"page_label": "1"})]

    monkeypatch.setattr(pdf_parser, "PDFReader", DummyReader)
    assert pdf_parser.load_and_chunk_pdf_with_pages(str(pdf_file)) == []
    assert pdf_parser.load_and_chunk_pdf(str(pdf_file)) == []


def test_load_and_chunk_pdf_preserves_cross_page_and_page_labels(tmp_path, monkeypatch):
    pdf_file = tmp_path / "sample.pdf"
    pdf_file.write_bytes(b"%PDF-1.4\n")

    monkeypatch.setattr(
        pdf_parser,
        "get_settings",
        lambda: Settings(_env_file=None, chunk_size=30, chunk_overlap=5),
    )

    page1 = (
        "Alpha section discusses vector embeddings, cosine similarity, and document ingestion. "
        "It continues with extra details about chunking strategies and overlapping windows"
    )
    page2 = (
        "across page boundaries so no sentence context is lost during parsing. "
        "Beta section covers FastAPI endpoints, Qdrant filtering, and citation formatting."
    )

    class DummyReader:
        def load_data(self, file):
            return [
                SimpleNamespace(text=page1, metadata={"page_label": "1"}),
                SimpleNamespace(text=page2, metadata={"page_label": "2"}),
            ]

    monkeypatch.setattr(pdf_parser, "PDFReader", DummyReader)

    items = pdf_parser.load_and_chunk_pdf_with_pages(str(pdf_file))
    assert len(items) >= 2
    labels = [item["page_label"] for item in items]
    assert labels[0] == "1"
    assert any(lbl in ("2", "1-2") for lbl in labels[1:])

    plain = pdf_parser.load_and_chunk_pdf(str(pdf_file))
    assert plain == [item["text"] for item in items]
    get_settings.cache_clear()
