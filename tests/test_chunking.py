from rag.chunking import chunk_pages
from rag.ingestion import Page


def test_overlap_and_stable_ids():
    page = Page("doc", "a.pdf", 2, "one two three four five six", "hash")
    first = chunk_pages([page], 4, 2)
    assert first[0].text == "one two three four"
    assert first[1].text == "three four five six"
    assert first == chunk_pages([page], 4, 2)
    assert all(c.page_number == 2 and c.document_id == "doc" for c in first)
