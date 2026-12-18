import io
import sys
from rag.ingestion import ingest_pdfs


class PdfPage:
    def get_text(self, mode):
        return "PDF page text"


class Doc(list):
    needs_pass = False

    def close(self):
        pass


class FakeFitz:
    @staticmethod
    def open(**kwargs):
        return Doc([PdfPage()])


def test_metadata_preserved_and_invalid_files_reported(monkeypatch):
    monkeypatch.setitem(sys.modules, "fitz", FakeFitz)
    result = ingest_pdfs([io.BytesIO(b"%PDF-1.4 data"), io.BytesIO(b"not pdf")])
    assert (
        result.pages[0].page_number == 1
        and result.pages[0].document_name == "upload.pdf"
    )
    assert result.errors
