from rag.fusion import reciprocal_rank_fusion


def item(cid, rank):
    return {
        "chunk_id": cid,
        "document_name": cid + ".pdf",
        "page_number": 1,
        "rank": rank,
        "score": 99,
    }


def test_rrf_consensus_singleton_dedup_empty_and_constant():
    dense = [item("both", 1), item("dense", 2), item("both", 3)]
    sparse = [item("both", 1), item("sparse", 2)]
    out = reciprocal_rank_fusion(dense, sparse, k=1, top_k=3)
    assert out[0]["chunk_id"] == "both"
    assert len(out) == 3 and out[0]["score"] == 1.0
    assert reciprocal_rank_fusion([], [], top_k=5) == []
    assert (
        reciprocal_rank_fusion([item("a", 1)], [item("b", 1)], k=10)[0]["chunk_id"]
        == "a"
    )
    assert (
        reciprocal_rank_fusion([item("a", 1)], k=20)[0]["score"]
        < reciprocal_rank_fusion([item("a", 1)], k=1)[0]["score"]
    )
