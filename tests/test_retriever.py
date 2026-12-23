import pytest
from src.retriever import Evidence, RetrievalResult, has_sufficient_evidence


def test_has_sufficient_evidence_filters_by_similarity_threshold():
    result = RetrievalResult(
        evidence=[
            Evidence(text="supported", metadata={"document_title": "Guide", "page": 3}, distance=0.2),
            Evidence(text="weak", metadata={"document_title": "Other", "page": 10}, distance=0.8),
        ]
    )

    assert has_sufficient_evidence(result, min_similarity=0.65)
    assert [item.text for item in result.filtered(0.35)] == ["supported"]


def test_no_evidence_is_insufficient():
    result = RetrievalResult(evidence=[])
    assert not has_sufficient_evidence(result, min_similarity=0.65)
    assert result.get_status(min_similarity=0.65) == "INSUFFICIENT_EVIDENCE"


def test_evidence_structure_exposes_source_fields():
    ev = Evidence(
        text="Neem cake application repels soil pests.",
        metadata={
            "document_id": "field_guide",
            "document_title": "Field Guide for Natural Farming",
            "source_file": "Field_Guide_for_Natural_Farming.pdf",
            "page": 45,
            "section": "Botanical Preparations",
            "source_type": "government_field_guide",
            "farming_approach": "natural_farming",
            "region": "India",
            "topic": "botanical_preparations",
        },
        distance=0.18,
    )
    assert ev.document_title == "Field Guide for Natural Farming"
    assert ev.source_file == "Field_Guide_for_Natural_Farming.pdf"
    assert ev.page == 45
    assert ev.section == "Botanical Preparations"
    assert ev.farming_approach == "natural_farming"
    assert ev.similarity_score == pytest.approx(0.82, 0.01)


def test_retriever_natural_farming_priority():
    result = RetrievalResult(
        evidence=[
            Evidence(
                text="Apply chemical insecticide spray",
                metadata={"document_title": "Conventional Manual", "farming_approach": "conventional/IPM", "page": 10},
                distance=0.15,
            ),
            Evidence(
                text="Apply Jeevamrit and botanical kashayam",
                metadata={"document_title": "Field Guide", "farming_approach": "natural_farming", "page": 20},
                distance=0.20,
            ),
        ]
    )

    prioritized = result.prioritized()
    # Natural farming evidence must come first despite slightly higher distance
    assert prioritized[0].farming_approach == "natural_farming"
    assert "Jeevamrit" in prioritized[0].text


def test_cosine_boundary_preserves_precision_and_negative_scores():
    exact = Evidence("accepted", distance=0.35)
    weak = Evidence("weak", similarity_score=0.649999)
    opposite = Evidence("opposite", distance=1.5)
    assert opposite.similarity_score == -0.5
    assert RetrievalResult([weak, exact, opposite]).filtered(0.65) == [exact]
    with pytest.raises(ValueError):
        Evidence("missing")


def test_chroma_rejects_missing_and_invalid_distances(monkeypatch):
    from unittest.mock import Mock
    from src.retriever import ChromaRetriever

    monkeypatch.setattr("src.retriever.embed_query", lambda *_: [1.0])
    retriever = ChromaRetriever()
    retriever._collection = Mock()
    retriever._collection.count.return_value = 8
    retriever._collection.query.return_value = {
        "documents": [["ok"] + ["bad"] * 7],
        "distances": [[0.35, None, float("nan"), -0.2, 2.1, "bad", False]],
    }
    result = retriever.retrieve("query", top_k=8)
    assert [(e.text, e.similarity_score) for e in result.evidence] == [("ok", 0.65)]
