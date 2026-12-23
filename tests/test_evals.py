"""Unit tests for BioShield AI English-only Langfuse + DeepEval evaluation pipeline."""

from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import BaseModel

from evals.dataset_loader import load_english_dataset
from evals.judge_llm import BioShieldJudgeLLM, get_judge_llm
from evals.run_eval import (
    _build_deepeval_metrics,
    compute_citation_doc_match,
    compute_status_match,
    parse_metric_names,
    run_evaluation,
)
from src.rag_pipeline import StructuredAdvisoryResult
from src.retriever import Evidence


def test_load_english_only_dataset():
    """Verify all 50 rows load with English-only inputs and valid expected statuses."""
    items = load_english_dataset()
    assert len(items) == 50

    for item in items:
        assert item.id
        assert set(item.input.keys()) == {"query", "crop", "problem", "preference"}
        assert all(not k.endswith("_GU") for k in item.input.keys())
        assert item.input["query"]
        assert item.expected["ground_truth"]
        assert item.expected["expected_status"] in {"SUCCESS", "INSUFFICIENT_EVIDENCE"}


def test_deterministic_scorers():
    """Verify status_match and catalog-mapped citation_doc_match."""
    assert compute_status_match("SUCCESS", "SUCCESS") == 1.0
    assert compute_status_match("INSUFFICIENT_EVIDENCE", "SUCCESS") == 0.0

    sources = [
        {
            "title": "Generic Protocols for Natural Farming",
            "page": 38,
            "section": "Botanical Preparations",
        }
    ]
    assert compute_citation_doc_match(sources, "generic_protocols_natural_farming") == 1.0
    assert compute_citation_doc_match(sources, "pest_and_disease_management") == 0.0
    assert compute_citation_doc_match([], "") == 1.0


def test_judge_llm_defaults_to_groq_free_tier_judge(monkeypatch):
    """Verify judge factory defaults to Groq free-tier openai/gpt-oss-120b and parses JSON schema."""
    monkeypatch.delenv("EVAL_JUDGE_PROVIDER", raising=False)
    monkeypatch.delenv("EVAL_JUDGE_MODEL", raising=False)
    judge = get_judge_llm()
    assert isinstance(judge, BioShieldJudgeLLM)
    assert judge.get_model_name() == "groq/openai/gpt-oss-120b"

    class VerdictSchema(BaseModel):
        verdict: str

    with patch.object(judge, "load_model") as mock_load:
        mock_load.return_value.generate.return_value = '```json\n{"verdict": "yes"}\n```'
        parsed = judge.generate("Check claim", schema=VerdictSchema)
        assert isinstance(parsed, VerdictSchema)
        assert parsed.verdict == "yes"


def test_run_evaluation_offline_smoke(tmp_path: Path):
    """Verify offline evaluation runs end-to-end with mocked RAG pipeline and writes report."""
    mock_evidence = [
        Evidence(
            text="Beejamrit is used for seed treatment before sowing.",
            distance=0.22,
            metadata={"document_title": "Pest and Disease Management", "page": 48},
        )
    ]

    def fake_answer_query(query: str, **kwargs):
        if "Imidacloprid" in query or "chemical" in query.lower():
            return StructuredAdvisoryResult(
                {"status": "INSUFFICIENT_EVIDENCE", "message": "Refused."},
                retrieved_evidence=[],
            )
        return StructuredAdvisoryResult(
            {
                "status": "SUCCESS",
                "possible_issue": "Seed-borne infection",
                "evidence_based_practices": ["Coat seeds with Beejamrit."],
                "why_relevant": "Protects seeds.",
                "precautions": ["Dry in shade."],
                "sources": [
                    {
                        "title": "Pest and Disease Management",
                        "page": 48,
                        "section": "Seed Treatment",
                    }
                ],
                "evidence_confidence": "Medium",
                "limitations": ["Prototype"],
            },
            retrieved_evidence=mock_evidence,
        )

    with patch("evals.run_eval.answer_query", side_effect=fake_answer_query):
        report = run_evaluation(
            run_name="unit-smoke",
            offline=True,
            skip_deepeval=True,
            limit=5,
            report_dir=tmp_path,
        )

    assert report["summary"]["total_items"] == 5
    assert report["summary"]["overall"]["status_match"] == 1.0
    assert Path(report["report_path"]).exists()


def test_judge_llm_retries_on_429():
    """Verify BioShieldJudgeLLM retries on HTTP 429 rate limits and succeeds."""
    judge = BioShieldJudgeLLM(provider="groq", model_name="openai/gpt-oss-120b", max_retries=2)

    with (
        patch.object(
            judge,
            "load_model",
        ) as mock_load,
        patch("evals.judge_llm.time.sleep") as mock_sleep,
    ):
        mock_load.return_value.generate.side_effect = [
            RuntimeError("Groq API returned HTTP 429: Please try again in 2.5s"),
            "ok",
        ]
        result = judge.generate("hello")

    assert result == "ok"
    mock_sleep.assert_called_once()
    assert mock_sleep.call_args[0][0] == pytest.approx(3.0)


def test_parse_metric_names_and_split_judge_models(monkeypatch):
    """Verify --metrics parsing and split primary/secondary Groq judge assignment."""
    monkeypatch.delenv("EVAL_JUDGE_PROVIDER", raising=False)
    monkeypatch.delenv("EVAL_JUDGE_MODEL", raising=False)
    monkeypatch.delenv("EVAL_SECONDARY_JUDGE_MODEL", raising=False)
    assert parse_metric_names("faithfulness,contextual_recall") == [
        "faithfulness",
        "contextual_recall",
    ]
    with pytest.raises(ValueError, match="Unsupported DeepEval metric"):
        parse_metric_names("faithfulness,unknown_metric")

    built = dict(_build_deepeval_metrics())
    assert built["faithfulness"].model.get_model_name() == "groq/openai/gpt-oss-120b"
    assert built["answer_relevancy"].model.get_model_name() == "groq/openai/gpt-oss-20b"
    assert built["contextual_recall"].model.get_model_name() == "groq/openai/gpt-oss-20b"


def test_nvidia_judge_provider_selection(monkeypatch):
    """Verify EVAL_JUDGE_PROVIDER=nvidia defaults to google/gemma-3-12b-it for all metrics."""
    monkeypatch.setenv("EVAL_JUDGE_PROVIDER", "nvidia")
    monkeypatch.delenv("EVAL_JUDGE_MODEL", raising=False)

    judge = get_judge_llm()
    assert judge.get_model_name() == "nvidia/google/gemma-3-12b-it"

    built = dict(_build_deepeval_metrics())
    assert built["faithfulness"].model.get_model_name() == "nvidia/google/gemma-3-12b-it"
    assert built["answer_relevancy"].model.get_model_name() == "nvidia/google/gemma-3-12b-it"
    assert built["contextual_recall"].model.get_model_name() == "nvidia/google/gemma-3-12b-it"


def test_nvidia_judge_paces_requests():
    """Verify NVIDIA judge defaults to 1.8s minimum spacing (~33 RPM) to avoid 429s."""
    judge = BioShieldJudgeLLM(provider="nvidia", model_name="google/gemma-3-12b-it")
    assert judge.min_interval_seconds == pytest.approx(1.8)

    with (
        patch.object(judge, "load_model") as mock_load,
        patch("evals.judge_llm.time.monotonic", side_effect=[10.0, 10.0, 10.2, 12.0]),
        patch("evals.judge_llm.time.sleep") as mock_sleep,
    ):
        mock_load.return_value.generate.return_value = "ok"
        assert judge.generate("first") == "ok"
        assert judge.generate("second") == "ok"

    mock_sleep.assert_called_once()
    assert mock_sleep.call_args[0][0] == pytest.approx(1.6)


def test_api_evaluation_pins_server_minimum_and_checks_resume(tmp_path):
    options = dict(run_name="remote", mode="api", api_url="http://api", offline=True,
                   skip_deepeval=True, resume=True, limit=1, report_dir=tmp_path)
    with patch("evals.run_eval.requests.get") as ready, patch("evals.run_eval.requests.post") as post:
        ready.return_value.json.return_value = {"min_similarity": 0.74}
        post.return_value.status_code = 200
        post.return_value.json.return_value = {"status": "INSUFFICIENT_EVIDENCE"}
        report = run_evaluation(**options)
        assert report["min_similarity"] == 0.74 and report["threshold"] == 0.26
        assert post.call_args.kwargs["json"]["threshold"] == 0.26
        ready.return_value.json.return_value = {"default_threshold": 0.2}
        with pytest.raises(ValueError, match="Checkpoint configuration changed"):
            run_evaluation(**options)
        with pytest.raises(ValueError, match="below the API minimum"):
            run_evaluation(**options, min_similarity=0.65)
