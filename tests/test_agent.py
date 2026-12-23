"""Tests for multi-provider tool-calling normalization and the two-tool agent loop."""

import json
from typing import Any, Dict, List

import pytest

from src.agent import agent_loop
from src.llm import GroqProvider, OllamaProvider
from src.retriever import Evidence, RetrievalResult


class _FakeResponse:
    def __init__(self, payload: Dict[str, Any], status_code: int = 200):
        self._payload = payload
        self.status_code = status_code
        self.text = json.dumps(payload)

    def json(self) -> Dict[str, Any]:
        return self._payload


class _RecordingTransport:
    def __init__(self, responses: List[_FakeResponse]):
        self._responses = list(responses)
        self.calls: List[Dict[str, Any]] = []

    def post(self, url: str, *, json: Dict[str, Any], headers: Dict[str, str], timeout: int):
        self.calls.append({"url": url, "json": json, "headers": headers, "timeout": timeout})
        return self._responses.pop(0)


def test_ollama_normalize():
    transport = _RecordingTransport([
        _FakeResponse({
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "filter_sources_by_metadata",
                            "arguments": {"region": "Gujarat"},
                        }
                    }
                ],
            }
        })
    ])
    provider = OllamaProvider(base_url="http://localhost:11434", model="granite3.3:2b")
    provider.transport = transport

    result = provider.generate_with_tools(
        messages=[{"role": "user", "content": "Gujarat natural farming"}],
        tools=[{"type": "function", "function": {"name": "filter_sources_by_metadata"}}],
        temperature=0.0,
    )

    assert result == {
        "content": "",
        "tool_calls": [
            {
                "id": "call_0",
                "name": "filter_sources_by_metadata",
                "arguments": '{"region": "Gujarat"}',
            }
        ],
    }
    sent_payload = transport.calls[0]["json"]
    assert "tool_choice" not in sent_payload
    assert sent_payload["stream"] is False


def test_groq_normalize():
    transport = _RecordingTransport([
        _FakeResponse({
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_abc123",
                                "type": "function",
                                "function": {
                                    "name": "search_knowledge_base",
                                    "arguments": '{"query": "pod borer neem"}',
                                },
                            }
                        ],
                    }
                }
            ]
        })
    ])
    provider = GroqProvider(api_key="test-key", model="llama-3.3-70b-versatile")
    provider.transport = transport

    result = provider.generate_with_tools(
        messages=[{"role": "user", "content": "How to manage pod borer?"}],
        tools=[{"type": "function", "function": {"name": "search_knowledge_base"}}],
        temperature=0.0,
    )

    assert result == {
        "content": None,
        "tool_calls": [
            {
                "id": "call_abc123",
                "name": "search_knowledge_base",
                "arguments": '{"query": "pod borer neem"}',
            }
        ],
    }
    assert transport.calls[0]["json"]["tool_choice"] == "auto"


def test_ollama_two_turn_tool_history_wire_format():
    transport = _RecordingTransport([
        _FakeResponse({
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "filter_sources_by_metadata",
                            "arguments": {"region": "Gujarat"},
                        }
                    }
                ],
            }
        }),
        _FakeResponse({
            "message": {
                "role": "assistant",
                "content": '{"possible_issue": "Pod borer", "evidence_based_practices": ["NSKE 5%"], "why_relevant": "Repellent", "precautions": ["Evening spray"]}',
                "tool_calls": [],
            }
        }),
    ])
    provider = OllamaProvider(base_url="http://localhost:11434", model="granite3.3:2b")
    provider.transport = transport

    messages: List[Dict[str, Any]] = [{"role": "user", "content": "Gujarat practices"}]
    turn1 = provider.generate_with_tools(messages, tools=[{"type": "function"}], temperature=0.0)
    messages.append({"role": "assistant", "tool_calls": turn1["tool_calls"]})
    messages.append({
        "role": "tool",
        "tool_call_id": turn1["tool_calls"][0]["id"],
        "content": '[{"document_id": "gujarat_natural_farming_science_univ"}]',
    })

    turn2 = provider.generate_with_tools(messages, tools=[], temperature=0.1)
    assert turn2["tool_calls"] == []

    turn2_messages = transport.calls[1]["json"]["messages"]
    assert turn2_messages[1]["role"] == "assistant"
    assert turn2_messages[1]["tool_calls"] == [
        {"function": {"name": "filter_sources_by_metadata", "arguments": {"region": "Gujarat"}}}
    ]
    assert turn2_messages[2] == {
        "role": "tool",
        "tool_name": "filter_sources_by_metadata",
        "content": '[{"document_id": "gujarat_natural_farming_science_univ"}]',
    }
    assert "tools" not in transport.calls[1]["json"]


def test_groq_two_turn_tool_history_wire_format():
    transport = _RecordingTransport([
        _FakeResponse({
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_xyz",
                                "type": "function",
                                "function": {
                                    "name": "search_knowledge_base",
                                    "arguments": '{"query": "neem spray"}',
                                },
                            }
                        ],
                    }
                }
            ]
        }),
        _FakeResponse({
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": '{"possible_issue": "Aphids"}',
                    }
                }
            ]
        }),
    ])
    provider = GroqProvider(api_key="test-key", model="llama-3.3-70b-versatile")
    provider.transport = transport

    messages: List[Dict[str, Any]] = [{"role": "user", "content": "Aphid control"}]
    turn1 = provider.generate_with_tools(messages, tools=[{"type": "function"}], temperature=0.0)
    messages.append({"role": "assistant", "tool_calls": turn1["tool_calls"]})
    messages.append({
        "role": "tool",
        "tool_call_id": turn1["tool_calls"][0]["id"],
        "content": "Spray 5% NSKE.",
    })

    turn2 = provider.generate_with_tools(messages, tools=[], temperature=0.1)
    assert turn2["tool_calls"] == []

    turn2_messages = transport.calls[1]["json"]["messages"]
    assert turn2_messages[1] == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_xyz",
                "type": "function",
                "function": {
                    "name": "search_knowledge_base",
                    "arguments": '{"query": "neem spray"}',
                },
            }
        ],
    }
    assert turn2_messages[2] == {
        "role": "tool",
        "tool_call_id": "call_xyz",
        "content": "Spray 5% NSKE.",
    }
    assert "tools" not in transport.calls[1]["json"]
    assert "tool_choice" not in transport.calls[1]["json"]


class _FakeRetriever:
    def __init__(self, evidence_items: List[Evidence]):
        self._evidence = evidence_items
        self.queries: List[str] = []

    def retrieve(self, query: str, top_k: int = 5, preference: str = "") -> RetrievalResult:
        self.queries.append(query)
        return RetrievalResult(evidence=self._evidence)


class _FakeToolLLM:
    def __init__(self, scripted_responses: List[Dict[str, Any]]):
        self._responses = list(scripted_responses)
        self.calls: List[Dict[str, Any]] = []

    def generate_with_tools(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        self.calls.append({
            "messages": list(messages),
            "tools": tools,
            "temperature": temperature,
        })
        return self._responses.pop(0)


def _sample_gujarat_evidence() -> Evidence:
    return Evidence(
        text="Apply Jeevamrutha @ 500 L/ha with irrigation water in Gujarat groundnut fields.",
        metadata={
            "document_id": "gujarat_natural_farming_science_univ",
            "document_title": "Gujarat Natural Farming Science University Manual",
            "source_file": "GujaratNaturalFarmingScienceUniversityGujarat.pdf",
            "page": 18,
            "section": "Soil Enrichment",
            "farming_approach": "natural_farming",
            "region": "Gujarat",
        },
        distance=0.20,
    )


def _valid_advisory_json() -> str:
    return json.dumps({
        "possible_issue": "Soil microbial depletion in Gujarat groundnut crop.",
        "evidence_based_practices": ["Apply Jeevamrutha @ 500 L/ha with irrigation water."],
        "why_relevant": "Enhances soil microbial activity under natural farming.",
        "precautions": ["Use freshly prepared Jeevamrutha within 7 days."],
        "sources": [{"title": "Fabricated Source", "page": 999, "section": "Fake"}],
        "limitations": ["Prototype decision-support tool."],
    })


def test_agent_filter_then_retrieve_success():
    ev_gujarat = _sample_gujarat_evidence()
    ev_other = Evidence(
        text="Unrelated national manual passage.",
        metadata={
            "document_id": "field_guide_natural_farming",
            "document_title": "Field Guide for Natural Farming",
            "page": 3,
            "section": "Intro",
        },
        distance=0.15,
    )
    retriever = _FakeRetriever([ev_gujarat, ev_other])
    llm = _FakeToolLLM([
        {
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "name": "filter_sources_by_metadata",
                    "arguments": '{"region": "Gujarat"}',
                }
            ],
        },
        {
            "content": None,
            "tool_calls": [
                {
                    "id": "call_2",
                    "name": "search_knowledge_base",
                    "arguments": '{"query": "Jeevamrutha groundnut", "document_id": "gujarat_natural_farming_science_univ"}',
                }
            ],
        },
        {"content": _valid_advisory_json(), "tool_calls": []},
    ])

    result = agent_loop("Gujarat groundnut soil enrichment", retriever=retriever, llm=llm, threshold=0.35)

    assert result.status == "SUCCESS"
    assert result.steps == 3
    assert len(result.retrieved_evidence) == 1
    assert result.retrieved_evidence[0].document_id == "gujarat_natural_farming_science_univ"
    assert result.sources == [
        {
            "title": "Gujarat Natural Farming Science University Manual",
            "page": 18,
            "section": "Soil Enrichment",
        }
    ]
    assert llm.calls[0]["temperature"] == 0.0
    assert llm.calls[1]["temperature"] == 0.0


def test_agent_insufficient_evidence():
    retriever = _FakeRetriever([])
    llm = _FakeToolLLM([
        {
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "name": "search_knowledge_base",
                    "arguments": '{"query": "alien crop blight"}',
                }
            ],
        },
        {
            "content": None,
            "tool_calls": [
                {
                    "id": "call_2",
                    "name": "search_knowledge_base",
                    "arguments": '{"query": "unknown blight"}',
                }
            ],
        },
        {
            "content": None,
            "tool_calls": [
                {
                    "id": "call_3",
                    "name": "search_knowledge_base",
                    "arguments": '{"query": "crop disease"}',
                }
            ],
        },
        {"content": "", "tool_calls": []},
    ])

    result = agent_loop("alien crop blight", retriever=retriever, llm=llm, threshold=0.35, max_steps=3)

    assert result.status == "INSUFFICIENT_EVIDENCE"
    assert result.steps == 3
    assert result.retrieved_evidence == []
    assert llm.calls[-1]["tools"] == []


def test_agent_max_steps_exceeded_forces_final_synthesis():
    ev = _sample_gujarat_evidence()
    retriever = _FakeRetriever([ev])
    llm = _FakeToolLLM([
        {
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "name": "search_knowledge_base",
                    "arguments": '{"query": "Jeevamrutha"}',
                }
            ],
        },
        {
            "content": None,
            "tool_calls": [
                {
                    "id": "call_2",
                    "name": "search_knowledge_base",
                    "arguments": '{"query": "Jeevamrutha dosage"}',
                }
            ],
        },
        {"content": _valid_advisory_json(), "tool_calls": []},
    ])

    result = agent_loop("Jeevamrutha", retriever=retriever, llm=llm, threshold=0.35, max_steps=2)

    assert result.status == "MAX_STEPS_EXCEEDED"
    assert result.steps == 2
    assert len(result.sources) == 1
    assert result.sources[0]["title"] == "Gujarat Natural Farming Science University Manual"
    # Final forced synthesis call must pass tools=[]
    assert llm.calls[-1]["tools"] == []
    assert llm.calls[-1]["temperature"] > 0.0


def test_agent_malformed_tool_arguments_recovers():
    ev = _sample_gujarat_evidence()
    retriever = _FakeRetriever([ev])
    llm = _FakeToolLLM([
        {
            "content": None,
            "tool_calls": [
                {
                    "id": "call_bad",
                    "name": "search_knowledge_base",
                    "arguments": '{"query": "Jeevamrutha',  # truncated JSON
                }
            ],
        },
        {
            "content": None,
            "tool_calls": [
                {
                    "id": "call_ok",
                    "name": "search_knowledge_base",
                    "arguments": '{"query": "Jeevamrutha"}',
                }
            ],
        },
        {"content": _valid_advisory_json(), "tool_calls": []},
    ])

    result = agent_loop("Jeevamrutha", retriever=retriever, llm=llm, threshold=0.35, max_steps=3)

    assert result.status == "SUCCESS"
    # Verify the malformed argument error was fed back as a tool observation
    tool_error_msg = llm.calls[1]["messages"][-1]
    assert tool_error_msg["role"] == "tool"
    assert "Tool error: malformed arguments" in tool_error_msg["content"]


def test_agent_filter_only_no_search_returns_insufficient_evidence():
    retriever = _FakeRetriever([_sample_gujarat_evidence()])
    llm = _FakeToolLLM([
        {
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "name": "filter_sources_by_metadata",
                    "arguments": '{"region": "Gujarat"}',
                }
            ],
        },
        {
            "content": None,
            "tool_calls": [
                {
                    "id": "call_2",
                    "name": "filter_sources_by_metadata",
                    "arguments": '{"farming_approach": "natural_farming"}',
                }
            ],
        },
        {"content": "", "tool_calls": []},
    ])

    result = agent_loop("Gujarat practices", retriever=retriever, llm=llm, threshold=0.35, max_steps=2)

    assert result.status == "INSUFFICIENT_EVIDENCE"
    assert result.retrieved_evidence == []
    assert retriever.queries == []

