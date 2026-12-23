"""Two-tool function-calling agent loop for BioShield AI."""

import json
import logging
from typing import Any, Dict, List, Optional

from src import config, tracing
from src.advisory_schema import InsufficientEvidenceOutput, parse_advisory_response
from src.document_catalog import CORE_DOCUMENTS, SECONDARY_DOCUMENTS
from src.prompts import SYSTEM_PROMPT, format_evidence_context
from src.rag_pipeline import (
    StructuredAdvisoryResult,
    determine_confidence,
    extract_verified_sources,
    get_llm_provider,
)
from src.retriever import ChromaRetriever, Evidence

logger = logging.getLogger("bioshield.agent")

AGENT_SYSTEM_PROMPT = (
    SYSTEM_PROMPT
    + "\n\nL. TOOL USAGE RULES\n"
    + "You have access to two tools:\n"
    + "1. filter_sources_by_metadata: find matching document_id values by farming_approach, region, or topic.\n"
    + "2. search_knowledge_base: retrieve grounded passages for a query (optionally scoped to a document_id).\n"
    + "Always retrieve evidence with search_knowledge_base before writing the final advisory JSON. "
    + "If a query targets a specific region or topic, call filter_sources_by_metadata first to scope your search."
)

TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "filter_sources_by_metadata",
            "description": "Find documents matching a farming approach, region, or topic.",
            "parameters": {
                "type": "object",
                "properties": {
                    "farming_approach": {"type": "string"},
                    "region": {"type": "string"},
                    "topic": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": "Retrieve passages relevant to a query, optionally scoped to one document.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "preference": {"type": "string"},
                    "document_id": {"type": "string"},
                },
                "required": ["query"],
            },
        },
    },
]


def filter_sources_by_metadata(
    farming_approach: str = "",
    region: str = "",
    topic: str = "",
) -> List[Dict[str, str]]:
    """Filter registered core and secondary documents by metadata attributes."""
    docs = list(CORE_DOCUMENTS.values()) + list(SECONDARY_DOCUMENTS.values())
    matches = [
        d
        for d in docs
        if (not farming_approach or d.get("farming_approach", "").lower() == farming_approach.lower())
        and (not region or d.get("region", "").lower() == region.lower())
        and (not topic or topic.lower() in d.get("topic", "").lower())
    ]
    return [
        {
            "document_id": d["document_id"],
            "document_title": d["document_title"],
            "farming_approach": d["farming_approach"],
            "region": d["region"],
            "topic": d["topic"],
        }
        for d in matches
    ]


def search_knowledge_base(
    query: str,
    preference: str = "",
    document_id: str = "",
    *,
    retriever: Any,
    min_similarity: float,
    collected_evidence: List[Evidence],
) -> str:
    """Retrieve passages meeting the similarity threshold, optionally scoped to document_id."""
    retrieval_result = retriever.retrieve(query, preference=preference)
    hits = retrieval_result.filtered(min_similarity) if retrieval_result else []
    if document_id:
        hits = [h for h in hits if h.document_id == document_id]
    if not hits:
        return "No evidence met threshold for this query."
    collected_evidence.extend(hits)
    return format_evidence_context(hits)


def execute_tool(
    name: str,
    args: Dict[str, Any],
    collected_evidence: List[Evidence],
    *,
    retriever: Any,
    min_similarity: float,
) -> str:
    """Dispatch a tool call with an error boundary for invalid arguments or unknown tools."""
    try:
        if name == "filter_sources_by_metadata":
            return json.dumps(filter_sources_by_metadata(**args))
        if name == "search_knowledge_base":
            return search_knowledge_base(
                **args,
                retriever=retriever,
                min_similarity=min_similarity,
                collected_evidence=collected_evidence,
            )
        return f"Tool error: unknown tool '{name}'"
    except (TypeError, ValueError, KeyError) as exc:
        return f"Tool error: {exc}"


def _finalize(
    state: str,
    content: Optional[str],
    collected_evidence: List[Evidence],
    steps: int,
) -> StructuredAdvisoryResult:
    """Build the final StructuredAdvisoryResult with deterministic citation metadata."""
    if state == "INSUFFICIENT_EVIDENCE":
        return StructuredAdvisoryResult(
            InsufficientEvidenceOutput().to_dict(),
            retrieved_evidence=collected_evidence,
            steps=steps,
        )

    verified_sources = extract_verified_sources(collected_evidence)
    calibrated_confidence = determine_confidence(collected_evidence)
    advisory = parse_advisory_response(content or "", fallback_sources=verified_sources)
    data = advisory.to_dict()
    data["status"] = state
    data["sources"] = verified_sources
    data["evidence_confidence"] = calibrated_confidence
    return StructuredAdvisoryResult(data, retrieved_evidence=collected_evidence, steps=steps)


def agent_loop(
    query: str,
    retriever: Optional[Any] = None,
    llm: Optional[Any] = None,
    threshold: Optional[float] = None,
    max_steps: int = 3,
    *, min_similarity: Optional[float] = None,
) -> StructuredAdvisoryResult:
    """Run a bounded two-tool function-calling agent loop with forced final synthesis."""
    minimum = config.resolve_similarity(min_similarity, threshold)
    eff_retriever = retriever if retriever is not None else ChromaRetriever()
    eff_llm = llm if llm is not None else get_llm_provider()

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT},
        {"role": "user", "content": query},
    ]
    collected_evidence: List[Evidence] = []

    for step in range(max_steps):
        with tracing.observation(
            f"agent-step-{step + 1}",
            "generation",
            model=getattr(eff_llm, "model", None),
            model_parameters={"temperature": 0.0},
        ):
            msg = eff_llm.generate_with_tools(messages, tools=TOOLS, temperature=0.0)

        if not msg.get("tool_calls"):
            if not collected_evidence:
                return _finalize("INSUFFICIENT_EVIDENCE", None, collected_evidence, step + 1)
            return _finalize("SUCCESS", msg.get("content"), collected_evidence, step + 1)

        messages.append({"role": "assistant", "tool_calls": msg["tool_calls"]})
        for tc in msg["tool_calls"]:
            try:
                args = json.loads(tc["arguments"])
                if not isinstance(args, dict):
                    raise ValueError("Tool arguments must decode to a JSON object.")
            except (json.JSONDecodeError, ValueError, TypeError) as exc:
                obs = f"Tool error: malformed arguments ({exc})"
            else:
                obs = execute_tool(
                    tc["name"],
                    args,
                    collected_evidence,
                    retriever=eff_retriever,
                    min_similarity=minimum,
                )
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": obs})

    # Max steps hit mid-loop: force one tools-off call for a real synthesis attempt
    with tracing.observation(
        "agent-final-synthesis",
        "generation",
        model=getattr(eff_llm, "model", None),
        model_parameters={"temperature": config.LLM_TEMPERATURE},
    ):
        final_msg = eff_llm.generate_with_tools(
            messages,
            tools=[],
            temperature=config.LLM_TEMPERATURE,
        )

    if collected_evidence:
        return _finalize("MAX_STEPS_EXCEEDED", final_msg.get("content"), collected_evidence, max_steps)
    return _finalize("INSUFFICIENT_EVIDENCE", None, collected_evidence, max_steps)
