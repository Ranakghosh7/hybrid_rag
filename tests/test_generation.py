import pytest
from rag.generation import OllamaGenerator, INSUFFICIENT_EVIDENCE


def test_empty_evidence_is_insufficient_without_provider():
    assert OllamaGenerator().generate("q", []) == INSUFFICIENT_EVIDENCE


class FailedSession:
    def get(self, *args, **kwargs):
        raise __import__("requests").ConnectionError()


def test_provider_failure_is_actionable():
    with pytest.raises(RuntimeError, match="Ollama is unavailable"):
        OllamaGenerator(session=FailedSession()).generate(
            "q", [{"document_name": "x", "page_number": 1, "text": "text"}]
        )
