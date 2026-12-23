"""Automated UI tests for BioShield AI Streamlit application using AppTest."""

import pytest
from streamlit.testing.v1 import AppTest

@pytest.fixture(autouse=True)
def api(monkeypatch):
    def request(url, path, **kwargs):
        if path == "/readyz":
            return {"ready": True, "indexed_chunks": 471, "model": "test", "provider": "ollama",
                    "min_similarity": getattr(request, "minimum", None)}
        request.payload = kwargs["payload"]
        return request.result

    monkeypatch.setattr("src.ui_helpers.api_request", request)
    return request


def test_app_ui_renders_initial_state():
    at = AppTest.from_file("../app.py", default_timeout=30)
    at.run()

    assert not at.exception
    assert any("471 chunks" in item.value for item in at.sidebar.success)
    # Verify title and subtitle in markdown
    markdown_texts = [str(m.value) for m in at.markdown]
    assert any("BioShield AI" in t for t in markdown_texts)
    assert any("Natural Farming Pest Advisory Assistant" in t for t in markdown_texts)

    # Verify prominent disclaimer
    warning_texts = [str(w.value) for w in at.warning]
    assert any("Important Disclaimer" in t for t in warning_texts)

    # Verify sidebar
    sidebar_headers = [str(h.value) for h in at.sidebar.header]
    assert any("Responsible AI" in h for h in sidebar_headers)

    # Verify 3 demo mode buttons exist
    assert len(at.button) >= 4  # 3 preset buttons + 1 submit button

    # Verify input fields
    assert len(at.text_input) >= 2  # crop, problem
    assert len(at.selectbox) >= 1   # farming approach
    assert len(at.text_area) >= 1   # question


def test_ui_only_sends_explicit_stricter_cutoff(api):
    api.minimum = 0.67
    api.result = {"status": "INSUFFICIENT_EVIDENCE", "retrieved_evidence": []}
    at = AppTest.from_file("../app.py", default_timeout=30).run()
    assert at.slider[0].value == 0.67
    at.text_area(key="question_field").input("What is Jeevamrut?")
    next(b for b in at.button if "Generate" in b.label).click().run()
    assert not at.exception and "min_similarity" not in api.payload
    at.slider[0].set_value(0.75)
    next(b for b in at.button if "Generate" in b.label).click().run()
    assert not at.exception and api.payload["min_similarity"] == 0.75


def test_app_ui_example_preset_button_populates_inputs():
    """Verify clicking an example query preset populates the form fields."""
    at = AppTest.from_file("../app.py", default_timeout=30)
    at.run()

    # Click the first example button
    at.button[0].click().run()

    assert not at.exception
    assert at.session_state["crop_field"] == "Various"
    assert "pests" in at.session_state["problem_field"].lower()
    assert at.session_state["approach_field"] == "Natural farming"
    assert len(at.session_state["question_field"]) > 0


def test_app_ui_renders_structured_advisory_when_evidence_sufficient(api):
    """Verify UI displays the 7 structured sections and retrieved evidence on successful generation."""
    mock_result_data = {
        "possible_issue": "Aphids and whiteflies infesting foliage",
        "evidence_based_practices": ["Neem Seed Kernel Extract (NSKE 5%)", "Agniastra spray"],
        "why_relevant": "Botanical extracts act as feeding deterrents and repellent against soft-bodied insects.",
        "precautions": ["Spray during evening hours", "Avoid excessive application in hot sun"],
        "sources": [
            {"title": "Field_Guide_for_Natural_Farming.pdf", "page": 14, "section": "Botanical Preparations"}
        ],
        "evidence_confidence": "High",
        "limitations": ["Prototype decision-support advisory. Verify with local KVK experts."],
    }
    api.result = dict(mock_result_data, status="SUCCESS", retrieved_evidence=[
        {"text": "Test passage", "distance": 0.18, "page": 14, "document_title": "Field Guide",
         "section": "Botanical Preparations", "metadata": {}}
    ])

    at = AppTest.from_file("../app.py", default_timeout=30)
    at.run()

    # Fill inputs and submit
    at.text_input(key="crop_field").input("Cotton")
    at.text_input(key="problem_field").input("Insects on leaves")
    at.text_area(key="question_field").input("How to treat sustainably?")
    submit_btn = [b for b in at.button if "Generate" in str(b.label)][0]
    submit_btn.click().run()

    assert not at.exception
    markdown_texts = " ".join([str(m.value) for m in at.markdown])

    assert "min_similarity" not in api.payload and "threshold" not in api.payload
    # Verify the 7 sections are rendered
    assert "1. Possible Issue" in markdown_texts
    assert "2. Evidence-Based Sustainable Practices" in markdown_texts
    assert "3. Why This May Be Relevant" in markdown_texts
    assert "4. Precautions" in markdown_texts
    assert "5. Sources" in markdown_texts
    assert "6. Evidence Confidence" in markdown_texts
    assert "7. Limitations" in markdown_texts
    assert "High Evidence Confidence" in markdown_texts
    assert any("Retrieved Evidence" in str(e.label) for e in at.expander)


def test_app_ui_renders_insufficient_evidence_safe_fallback(api):
    """Verify UI shows safe refusal notice when evidence is insufficient."""
    mock_insufficient_data = {
        "status": "INSUFFICIENT_EVIDENCE",
        "message": "I could not find sufficient verified information in the current knowledge base to answer this safely.",
        "sources": [],
        "evidence_confidence": "Low",
    }
    api.result = dict(mock_insufficient_data, retrieved_evidence=[])

    at = AppTest.from_file("../app.py", default_timeout=30)
    at.run()

    # Fill inputs and submit
    at.text_input(key="crop_field").input("Tomato")
    at.text_input(key="problem_field").input("Chemical schedule")
    submit_btn = [b for b in at.button if "Generate" in str(b.label)][0]
    submit_btn.click().run()

    assert not at.exception
    warning_texts = [str(w.value) for w in at.warning]
    info_texts = [str(i.value) for i in at.info]

    assert any("could not find sufficient verified information" in t for t in warning_texts)
    assert any("consult a qualified agricultural expert" in t for t in info_texts)
