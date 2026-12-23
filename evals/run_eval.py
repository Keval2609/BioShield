"""Run Langfuse + DeepEval evaluation against BioShield AI (English-only)."""

import argparse
import hashlib
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from contextlib import closing, nullcontext
import sqlite3
from typing import Any, Dict, List, Optional
import requests

from evals.dataset_loader import DEFAULT_CSV_PATH, EvalDatasetItem, load_english_dataset
from evals.judge_llm import (
    DEFAULT_GROQ_SECONDARY_JUDGE_MODEL,
    DEFAULT_JUDGE_PROVIDER,
    get_judge_llm,
)
from evals.sync_dataset import DEFAULT_DATASET_NAME
from src import config
from src.llm import retry_delay
from src.document_catalog import CORE_DOCUMENTS, SECONDARY_DOCUMENTS
from src.rag_pipeline import answer_query

DEFAULT_REPORT_DIR = config.PROJECT_ROOT / "evals" / "reports"
VALID_DEEPEVAL_METRICS = ("faithfulness", "answer_relevancy", "contextual_recall")


def _doc_id_to_titles() -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for meta in list(CORE_DOCUMENTS.values()) + list(SECONDARY_DOCUMENTS.values()):
        doc_id = str(meta.get("document_id", "")).strip()
        title = str(meta.get("document_title", "")).strip()
        if doc_id and title:
            mapping[doc_id] = title
    return mapping


DOC_ID_TO_TITLE = _doc_id_to_titles()


def compute_status_match(actual_status: str, expected_status: str) -> float:
    """Return 1.0 when actual pipeline status matches expected status, else 0.0."""
    return 1.0 if actual_status.strip() == expected_status.strip() else 0.0


def compute_citation_doc_match(
    sources: List[Dict[str, Any]],
    expected_doc_id: str,
) -> float:
    """Return 1.0 if expected_doc_id (or its catalog title) is cited in retrieved sources."""
    target_id = expected_doc_id.strip().lower()
    if not target_id:
        return 1.0 if not sources else 0.0

    expected_title = DOC_ID_TO_TITLE.get(expected_doc_id.strip(), "").lower()
    for src in sources:
        src_id = str(src.get("document_id", "")).strip().lower()
        src_title = str(src.get("title", "")).strip().lower()
        if src_id == target_id or (expected_title and src_title == expected_title):
            return 1.0
    return 0.0


def _call_local_pipeline(
    item_input: Dict[str, str],
    min_similarity: float,
) -> Dict[str, Any]:
    result = answer_query(
        query=item_input["query"],
        crop=item_input.get("crop", ""),
        problem=item_input.get("problem", ""),
        preference=item_input.get("preference", ""),
        min_similarity=min_similarity,
    )
    distances = [ev.distance for ev in result.retrieved_evidence]
    return {
        "status": result.status,
        "answer": result.answer,
        "sources": result.sources,
        "retrieval_context": [ev.text for ev in result.retrieved_evidence],
        "retrieved_count": len(result.retrieved_evidence),
        "min_distance": min(distances) if distances else None,
    }


def _call_api_pipeline(
    item_input: Dict[str, str],
    threshold: Optional[float],
    api_url: str,
    api_token: str,
) -> Dict[str, Any]:
    endpoint = f"{api_url.rstrip('/')}/v1/advisory"
    payload: Dict[str, Any] = {
        "query": item_input["query"],
        "crop": item_input.get("crop", ""),
        "problem": item_input.get("problem", ""),
        "preference": item_input.get("preference", ""),
    }
    if threshold is not None:
        payload["threshold"] = threshold

    headers = {"Authorization": f"Bearer {api_token}"} if api_token else {}
    resp = None
    for attempt in range(4):
        resp = requests.post(endpoint, json=payload, headers=headers, timeout=65)
        if resp.status_code not in (429, 503) or attempt == 3:
            break
        retry_after = resp.headers.get("Retry-After")
        wait_s = retry_delay(retry_after) + 1 if retry_after else 15 * (attempt + 1)
        print(f"Advisory API returned {resp.status_code}. Retrying in {wait_s:.0f}s.", flush=True)
        time.sleep(wait_s)

    assert resp is not None
    resp.raise_for_status()
    data = resp.json()

    passages = data.get("retrieved_evidence", [])
    distances = [p.get("distance") for p in passages if p.get("distance") is not None]
    answer_parts = [
        str(data.get("possible_issue", "")).strip(),
        "\n".join(str(p) for p in data.get("evidence_based_practices", [])),
        str(data.get("why_relevant", "")).strip(),
        "\n".join(str(p) for p in data.get("precautions", [])),
    ]
    answer_text = data.get("message") or "\n\n".join(part for part in answer_parts if part)
    return {
        "status": str(data.get("status", "SUCCESS")),
        "answer": str(answer_text),
        "sources": data.get("sources", []),
        "retrieval_context": [str(p.get("text", "")) for p in passages if p.get("text")],
        "retrieved_count": len(passages),
        "min_distance": min(distances) if distances else None,
    }


def parse_metric_names(raw_metrics: Optional[str]) -> List[str]:
    """Parse and validate comma-separated DeepEval metric names."""
    if not raw_metrics:
        return list(VALID_DEEPEVAL_METRICS)
    selected = [m.strip().lower() for m in raw_metrics.split(",") if m.strip()]
    invalid = [m for m in selected if m not in VALID_DEEPEVAL_METRICS]
    if invalid:
        raise ValueError(
            f"Unsupported DeepEval metric(s): {invalid}. "
            f"Valid options: {list(VALID_DEEPEVAL_METRICS)}"
        )
    return list(dict.fromkeys(selected))


def _build_deepeval_metrics(
    selected_metrics: Optional[List[str]] = None,
    primary_judge: Optional[Any] = None,
    secondary_judge: Optional[Any] = None,
) -> List[tuple]:
    from deepeval.metrics import (
        AnswerRelevancyMetric,
        ContextualRecallMetric,
        FaithfulnessMetric,
    )

    names = selected_metrics or list(VALID_DEEPEVAL_METRICS)
    eff_primary = primary_judge or get_judge_llm()
    judge_provider = (os.environ.get("EVAL_JUDGE_PROVIDER") or DEFAULT_JUDGE_PROVIDER).lower()
    if secondary_judge is not None:
        eff_secondary = secondary_judge
    elif judge_provider == "groq":
        secondary_model = (
            os.environ.get("EVAL_SECONDARY_JUDGE_MODEL") or DEFAULT_GROQ_SECONDARY_JUDGE_MODEL
        )
        eff_secondary = get_judge_llm(model_name=secondary_model)
    else:
        eff_secondary = eff_primary

    metric_factories = {
        "faithfulness": lambda: FaithfulnessMetric(
            threshold=0.8, model=eff_primary, include_reason=True
        ),
        "answer_relevancy": lambda: AnswerRelevancyMetric(
            threshold=0.7, model=eff_secondary, include_reason=True
        ),
        "contextual_recall": lambda: ContextualRecallMetric(
            threshold=0.7, model=eff_secondary, include_reason=True
        ),
    }
    return [(name, metric_factories[name]()) for name in names]


def _score_mean(records: List[Dict[str, Any]], key: str) -> Optional[float]:
    vals = [r["scores"][key] for r in records if key in r["scores"] and r["scores"][key] is not None]
    if not vals:
        return None
    return round(sum(vals) / len(vals), 4)


def summarize_results(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute overall and per-expected-status aggregate scores."""
    success_records = [r for r in records if r["expected_status"] == "SUCCESS"]
    refusal_records = [r for r in records if r["expected_status"] == "INSUFFICIENT_EVIDENCE"]

    return {
        "total_items": len(records),
        "overall": {
            "status_match": _score_mean(records, "status_match"),
        },
        "success_bucket": {
            "count": len(success_records),
            "status_match": _score_mean(success_records, "status_match"),
            "citation_doc_match": _score_mean(success_records, "citation_doc_match"),
            "faithfulness": _score_mean(success_records, "faithfulness"),
            "answer_relevancy": _score_mean(success_records, "answer_relevancy"),
            "contextual_recall": _score_mean(success_records, "contextual_recall"),
        },
        "insufficient_evidence_bucket": {
            "count": len(refusal_records),
            "status_match": _score_mean(refusal_records, "status_match"),
        },
    }


def evaluation_minimum(mode, api_url, min_similarity=None, threshold=None):
    """Pin the effective cutoff for all requests and checkpoint comparisons."""
    if mode != "api":
        return config.resolve_similarity(min_similarity, threshold)
    response = requests.get(f"{api_url.rstrip('/')}/readyz", timeout=65)
    response.raise_for_status()
    health = response.json()
    if "min_similarity" in health:
        floor = config.checked_similarity(health["min_similarity"])
    else:
        floor = config.resolve_similarity(threshold=health["default_threshold"])
    if threshold is None and min_similarity is None:
        return floor
    requested = config.resolve_similarity(min_similarity, threshold)
    if requested < floor:
        raise ValueError("Use local evaluation to test below the API minimum")
    return requested


def run_evaluation(
    run_name: str,
    dataset_name: str = DEFAULT_DATASET_NAME,
    csv_path: Optional[Path] = None,
    mode: str = "local",
    threshold: Optional[float] = None,
    limit: Optional[int] = None,
    offline: bool = False,
    skip_deepeval: bool = False,
    selected_metrics: Optional[List[str]] = None,
    api_url: str = "",
    api_token: str = "",
    report_dir: Optional[Path] = None,
    resume: bool = False,
    interval: float = 0,
    min_similarity: Optional[float] = None,
) -> Dict[str, Any]:
    """Execute evaluation across dataset items, optionally logging to Langfuse."""
    minimum = evaluation_minimum(mode, api_url, min_similarity, threshold)
    # Keep the legacy wire format for compatibility with older API deployments.
    threshold = config.cosine_complement(minimum)
    langfuse = None
    eval_items: List[Any] = []

    if offline:
        eval_items = load_english_dataset(csv_path=csv_path)
    else:
        if resume or interval:
            raise ValueError("--resume and --interval require CSV mode (--offline)")
        from langfuse import Langfuse

        langfuse = Langfuse()
        dataset = langfuse.get_dataset(dataset_name)
        eval_items = list(dataset.items)

    if limit is not None:
        eval_items = eval_items[:limit]

    metric_names = selected_metrics or list(VALID_DEEPEVAL_METRICS)
    metrics = [] if skip_deepeval else _build_deepeval_metrics(selected_metrics=metric_names)
    if not skip_deepeval:
        from deepeval.test_case import LLMTestCase
    else:
        LLMTestCase = None  # type: ignore[assignment]

    records: List[Dict[str, Any]] = []

    def _score_item(
        item_id: str,
        inp: Dict[str, Any],
        exp: Dict[str, Any],
        meta: Dict[str, Any],
        out: Dict[str, Any],
    ) -> Dict[str, Any]:
        expected_status = str(exp["expected_status"])
        scores: Dict[str, float] = {
            "status_match": compute_status_match(out["status"], expected_status),
        }
        reasons: Dict[str, str] = {}

        if expected_status == "SUCCESS":
            scores["citation_doc_match"] = compute_citation_doc_match(
                out["sources"],
                str(exp.get("source_document_id", "")),
            )

        if (
            not skip_deepeval
            and expected_status == "SUCCESS"
            and out["status"] == "SUCCESS"
            and LLMTestCase is not None
        ):
            test_case = LLMTestCase(
                input=inp["query"],
                actual_output=out["answer"],
                retrieval_context=out["retrieval_context"],
                expected_output=str(exp["ground_truth"]),
            )
            for m_name, metric in metrics:
                metric.measure(test_case)
                scores[m_name] = float(metric.score) if metric.score is not None else 0.0
                reasons[m_name] = str(getattr(metric, "reason", "") or "")

        return {
            "id": item_id,
            "bucket": meta.get("bucket", ""),
            "expected_status": expected_status,
            "actual_status": out["status"],
            "retrieved_count": out["retrieved_count"],
            "min_distance": out["min_distance"],
            "max_similarity": (config.cosine_complement(out["min_distance"])
                               if out["min_distance"] is not None else None),
            "scores": scores,
            "reasons": reasons,
        }

    if offline:
        if interval < 0:
            raise ValueError("--interval must be nonnegative")
        out_dir = report_dir or DEFAULT_REPORT_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = out_dir / f"{run_name}.checkpoint.sqlite3"
        with closing(sqlite3.connect(checkpoint)) if resume else nullcontext(None) as db:
            if db is not None:
                settings = [hashlib.sha256((csv_path or DEFAULT_CSV_PATH).read_bytes()).hexdigest(),
                            mode, api_url, {"min_similarity": minimum},
                            skip_deepeval, metric_names, config.LLM_PROVIDER, config.GROQ_MODEL,
                            [os.getenv(k) for k in ("EVAL_JUDGE_PROVIDER", "EVAL_JUDGE_MODEL", "EVAL_SECONDARY_JUDGE_MODEL")]]
                signature = json.dumps(settings)
                db.execute("CREATE TABLE IF NOT EXISTS results (id TEXT PRIMARY KEY, settings TEXT, record TEXT)")
                if db.execute("SELECT 1 FROM results WHERE settings != ? LIMIT 1", (signature,)).fetchone():
                    raise ValueError("Checkpoint configuration changed. Choose a new run name.")
            called = False
            for item in eval_items:
                if db is not None:
                    saved = db.execute("SELECT record FROM results WHERE id = ?", (item.id,)).fetchone()
                    if saved:
                        records.append(json.loads(saved[0]))
                        continue
                if called and interval:
                    time.sleep(interval)
                called = True
                out = (
                    _call_api_pipeline(item.input, threshold=threshold, api_url=api_url, api_token=api_token)
                    if mode == "api"
                    else _call_local_pipeline(item.input, min_similarity=minimum)
                )
                record = _score_item(item.id, item.input, item.expected, item.metadata, out)
                if db is not None:
                    with db:
                        db.execute("INSERT INTO results VALUES (?, ?, ?)", (item.id, signature, json.dumps(record)))
                records.append(record)
    else:
        from langfuse import Evaluation

        def _lf_task(*, item: Any, **kwargs: Any) -> Dict[str, Any]:
            inp = dict(item.input)
            out = (
                _call_api_pipeline(inp, threshold=threshold, api_url=api_url, api_token=api_token)
                if mode == "api"
                else _call_local_pipeline(inp, min_similarity=minimum)
            )
            out["item_id"] = str(getattr(item, "id", "") or "")
            return out

        def _lf_evaluator(
            *,
            input: Any,
            output: Any,
            expected_output: Any,
            metadata: Any = None,
            **kwargs: Any,
        ) -> List[Any]:
            inp = dict(input)
            exp = dict(expected_output)
            meta = dict(metadata or {})
            record = _score_item(
                item_id=str(output.get("item_id") or meta.get("id", "")),
                inp=inp,
                exp=exp,
                meta=meta,
                out=output,
            )
            records.append(record)
            return [
                Evaluation(
                    name=s_name,
                    value=s_val,
                    comment=record["reasons"].get(s_name) or None,
                )
                for s_name, s_val in record["scores"].items()
            ]

        langfuse.run_experiment(
            name=run_name,
            run_name=run_name,
            data=eval_items,
            task=_lf_task,
            evaluators=[_lf_evaluator],
            max_concurrency=1,
            _dataset_version=dataset.version,
        )
        langfuse.flush()

    summary = summarize_results(records)
    report = {
        "run_name": run_name,
        "dataset": dataset_name if not offline else str(csv_path or DEFAULT_CSV_PATH),
        "mode": mode,
        "offline": offline,
        "skip_deepeval": skip_deepeval,
        "min_similarity": minimum,
        "threshold": threshold,
        "summary": summary,
        "items": records,
    }

    out_dir = report_dir or DEFAULT_REPORT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"{run_name}.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["report_path"] = str(report_path)
    return report


def main() -> None:
    default_run = f"eval-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
    parser = argparse.ArgumentParser(description="Run Langfuse + DeepEval evaluation on BioShield AI")
    parser.add_argument("--run-name", default=default_run, help="Langfuse run name and report filename")
    parser.add_argument("--dataset", default=DEFAULT_DATASET_NAME, help="Langfuse dataset name")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV_PATH, help="CSV path when using --offline")
    parser.add_argument("--mode", choices=["local", "api"], default="api", help="Target local pipeline or FastAPI")
    cutoff = parser.add_mutually_exclusive_group()
    cutoff.add_argument("--min-similarity", type=float, help="Minimum cosine similarity")
    cutoff.add_argument("--threshold", type=float, help="Legacy maximum cosine distance")
    parser.add_argument("--limit", type=int, default=None, help="Optional max items to evaluate")
    parser.add_argument("--offline", action="store_true", help="Load from CSV and skip Langfuse logging")
    parser.add_argument("--skip-deepeval", action="store_true", help="Run deterministic checks only")
    parser.add_argument(
        "--metrics",
        default=",".join(VALID_DEEPEVAL_METRICS),
        help="Comma-separated DeepEval metrics (faithfulness,answer_relevancy,contextual_recall)",
    )
    parser.add_argument("--api-url", default=os.environ.get("ADVISORY_API_URL", "http://localhost:8000"))
    parser.add_argument("--api-token", default=os.environ.get("ADVISORY_API_TOKEN", ""))
    parser.add_argument("--resume", action="store_true", help="Checkpoint completed CSV items and reuse them on restart")
    parser.add_argument("--interval", type=float, default=0, help="Seconds to wait between CSV items")
    args = parser.parse_args()

    report = run_evaluation(
        run_name=args.run_name,
        dataset_name=args.dataset,
        csv_path=args.csv,
        mode=args.mode,
        threshold=args.threshold,
        min_similarity=args.min_similarity,
        limit=args.limit,
        offline=args.offline,
        skip_deepeval=args.skip_deepeval,
        selected_metrics=parse_metric_names(args.metrics),
        api_url=args.api_url,
        api_token=args.api_token,
        resume=args.resume,
        interval=args.interval,
    )

    print(json.dumps(report["summary"], indent=2))
    print(f"Report saved to: {report['report_path']}")


if __name__ == "__main__":
    main()
