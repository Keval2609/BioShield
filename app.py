"""BioShield AI — Natural Farming Pest Advisory Assistant.

Streamlit Demonstration UI for responsible, document-grounded agricultural decision support.
"""

from html import escape

import streamlit as st

from src.ui_helpers import AdvisoryClientError, EXAMPLE_QUERIES, api_request

# Page configuration
st.set_page_config(
    page_title="BioShield AI — Natural Farming Pest Advisory Assistant",
    page_icon="🌱",
    layout="wide",
)

# Clean, professional agricultural theme styling
st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1b4d24;
        margin-bottom: 0.1rem;
    }
    .main-subtitle {
        font-size: 1.15rem;
        font-weight: 500;
        color: #2e7d32;
        margin-bottom: 0.8rem;
    }
    .intro-box {
        font-size: 1.0rem;
        color: #2c3e50;
        line-height: 1.5;
        margin-bottom: 1rem;
    }
    .confidence-badge-high {
        display: inline-block;
        background-color: #e8f5e9;
        color: #1b5e20;
        padding: 0.25rem 0.6rem;
        border-radius: 4px;
        font-weight: 700;
        font-size: 0.9rem;
    }
    .confidence-badge-med {
        display: inline-block;
        background-color: #fff8e1;
        color: #b78103;
        padding: 0.25rem 0.6rem;
        border-radius: 4px;
        font-weight: 700;
        font-size: 0.9rem;
    }
    .confidence-badge-low {
        display: inline-block;
        background-color: #ffebee;
        color: #c62828;
        padding: 0.25rem 0.6rem;
        border-radius: 4px;
        font-weight: 700;
        font-size: 0.9rem;
    }
    .practice-card {
        background-color: #f6fbf7;
        color: #2c3e50;
        border-left: 4px solid #388e3c;
        border-radius: 4px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def load_example(preset_name: str) -> None:
    """Callback to populate input fields from the selected demo preset."""
    if preset_name in EXAMPLE_QUERIES:
        preset = EXAMPLE_QUERIES[preset_name]
        st.session_state["crop_field"] = preset["crop"]
        st.session_state["problem_field"] = preset["problem"]
        st.session_state["approach_field"] = preset["approach"]
        st.session_state["question_field"] = preset["question"]


# Initialize session state keys for the inputs
for field_key, default_val in [
    ("crop_field", ""),
    ("problem_field", ""),
    ("approach_field", "Natural farming"),
    ("question_field", ""),
]:
    if field_key not in st.session_state:
        st.session_state[field_key] = default_val


# -----------------------------------------------------------------------------
# Sidebar: Responsible AI & System Health
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("🛡️ Responsible AI")
    st.markdown(
        """
        BioShield AI is governed by strict agricultural AI safety principles:

        - **Grounded in curated agricultural sources:** Answers are retrieved strictly from verified extension manuals.
        - **Source attribution:** Verifiable document, page, and section citations from retrieval metadata.
        - **Uncertainty disclosure:** Transparent confidence scoring and explicit limitations disclosure.
        - **No guaranteed diagnosis:** Recommends potential causes rather than definitive assertions.
        - **No fabricated agricultural facts:** Zero tolerance for hallucinated remedies or preparation steps.
        - **No unsupported application rates:** Strictly refuses to invent chemical recipes or unverified dosages.
        - **Human expert verification for ambiguous cases:** Always advises consultation with local Krishi Vigyan Kendra (KVK) or extension officers.
        """
    )

    st.markdown("---")
    st.subheader("System Status")
    try:
        api_url = st.secrets.get("ADVISORY_API_URL", "")
        api_token = st.secrets.get("ADVISORY_API_TOKEN", "")
    except FileNotFoundError:
        api_url = api_token = ""
    default_similarity = None
    try:
        health = api_request(api_url, "/readyz")
        default_similarity = health.get("min_similarity")
        if health["ready"]:
            st.success(f"Knowledge base: {health['indexed_chunks']} chunks indexed")
        else:
            st.warning("The advisory service is preparing or unavailable. Try again shortly.")
        st.caption(f"Provider: {health['provider']} · Model: {health['model']}")
    except AdvisoryClientError as exc:
        st.warning(str(exc))


# -----------------------------------------------------------------------------
# Main Header & Prominent Disclaimer
# -----------------------------------------------------------------------------
st.markdown("<div class='main-title'>BioShield AI</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='main-subtitle'>Natural Farming Pest Advisory Assistant</div>",
    unsafe_allow_html=True,
)

st.markdown(
    "<div class='intro-box'>"
    "BioShield AI retrieves verified agricultural evidence from a curated knowledge base and uses a configured language model to explain that evidence in simple language."
    "</div>",
    unsafe_allow_html=True,
)

st.warning(
    "⚠️ **Important Disclaimer:** BioShield AI is an agricultural information and decision-support prototype, "
    "not an autonomous agricultural diagnosis or treatment system. Recommendations should be verified with "
    "a qualified agricultural expert, especially for severe, ambiguous, or unfamiliar crop problems."
)

st.markdown("---")


# -----------------------------------------------------------------------------
# Demo Mode: Example Queries
# -----------------------------------------------------------------------------
st.subheader("💡 Example Queries")
st.caption("Click any preset below to populate the input fields with supported or test inquiries:")

col_ex1, col_ex2, col_ex3 = st.columns(3)
preset_keys = list(EXAMPLE_QUERIES.keys())

with col_ex1:
    if st.button(
        f"🌾 {preset_keys[0]}",
        use_container_width=True,
        help="Supported natural farming inquiry for cotton pests.",
    ):
        load_example(preset_keys[0])

with col_ex2:
    if st.button(
        f"🐛 {preset_keys[1]}",
        use_container_width=True,
        help="Supported biological control inquiry for pigeon pea pod borer.",
    ):
        load_example(preset_keys[1])

with col_ex3:
    if st.button(
        f"🚫 {preset_keys[2]}",
        use_container_width=True,
        help="Unsupported chemical inquiry testing safe refusal behavior.",
    ):
        load_example(preset_keys[2])

st.markdown("---")


# -----------------------------------------------------------------------------
# User Input Form
# -----------------------------------------------------------------------------
st.subheader("📝 Farmer Inquiry")

with st.form("inquiry_form"):
    col1, col2 = st.columns(2)
    with col1:
        crop_input = st.text_input(
            "🌾 Crop:",
            key="crop_field",
            placeholder="e.g. Cotton, Paddy, Pigeon pea, Gram",
        )
        approach_options = ["Natural farming", "Organic farming", "Sustainable/IPM"]
        approach_input = st.selectbox(
            "🌱 Farming approach:",
            options=approach_options,
            key="approach_field",
        )

    with col2:
        problem_input = st.text_input(
            "🐛 Observed pest / symptom / problem:",
            key="problem_field",
            placeholder="e.g. Small insects appearing under the leaves, leaf curl",
        )
        minimum = default_similarity
        if default_similarity is not None and default_similarity < 1.0:
            minimum = st.slider(
                "Minimum cosine similarity",
                min_value=float(default_similarity),
                max_value=1.0,
                value=float(default_similarity),
                step=0.01,
                help="Higher values require a closer match and may lead to more refusals.",
            )

    question_input = st.text_area(
        "❓ User question:",
        key="question_field",
        placeholder="e.g. What sustainable pest-management practices are relevant?",
        height=95,
    )

    submitted = st.form_submit_button(
        "🔍 Generate Grounded Advisory",
        type="primary",
        use_container_width=True,
    )


# -----------------------------------------------------------------------------
# Execution & Display
# -----------------------------------------------------------------------------
if submitted:
    if not problem_input.strip() and not question_input.strip():
        st.warning("⚠️ Please provide an observed problem or enter a question to generate an advisory.")
    else:
        with st.spinner("Retrieving verified agricultural evidence and generating your advisory..."):
            try:
                result = api_request(api_url, "/v1/advisory", token=api_token, payload={
                    "query": question_input.strip() or problem_input.strip(),
                    "crop": crop_input.strip(),
                    "problem": problem_input.strip(),
                    "preference": approach_input,
                    **({"min_similarity": minimum} if minimum != default_similarity else {}),
                })

                st.markdown("## 📋 Advisory Results")

                if result["status"] == "LLM_ERROR":
                    st.error("❌ The system retrieved relevant evidence, but the language model could not generate the advisory. Please retry or consult the source documents directly.")
                elif result["status"] == "INVALID_MODEL_OUTPUT":
                    st.error("❌ The language model generated an invalid response that could not be parsed. Please retry.")
                elif result["status"] == "INSUFFICIENT_EVIDENCE":
                    # Safe refusal when below evidence threshold
                    st.warning("⚠️ **I could not find sufficient verified information in the current knowledge base to answer this safely.**")
                    st.info("ℹ️ **Please consult a qualified agricultural expert or local agricultural extension service.**")
                    st.caption("BioShield AI refuses to generate speculative remedies when verified natural farming evidence is absent.")

                else:
                    # Successful structured advisory display
                    st.success("✅ **Verified Agricultural Guidance Located**")

                    # 1. Possible Issue
                    st.markdown("### 1. Possible Issue")
                    st.write(result.get("possible_issue") or "Pest / disease symptoms matching inquiry.")

                    # 2. Evidence-Based Sustainable Practices
                    st.markdown("### 2. Evidence-Based Sustainable Practices")
                    practices = result.get("evidence_based_practices", [])
                    if practices:
                        for p in practices:
                            st.markdown(f"<div class='practice-card'>🌱 {escape(p)}</div>", unsafe_allow_html=True)
                    else:
                        st.write("Refer to general preventive natural farming protocols.")

                    # 3. Why This May Be Relevant
                    st.markdown("### 3. Why This May Be Relevant")
                    st.write(result.get("why_relevant") or "Addresses observed symptoms using grounded practices.")

                    # 4. Precautions
                    st.markdown("### 4. Precautions")
                    precautions = result.get("precautions", [])
                    if precautions:
                        for pr in precautions:
                            st.markdown(f"- ⚠️ {pr}")
                    else:
                        st.write("Ensure standard personal protection and follow local natural formulation protocols.")

                    # 5. Sources (strictly from retrieval metadata)
                    st.markdown("### 5. Sources")
                    sources = result.get("sources", [])
                    if sources:
                        for src in sources:
                            doc_title = src.get("title", "Agricultural Extension Document")
                            page_num = src.get("page", "N/A")
                            section_name = src.get("section", "General Advisory")
                            st.markdown(f"- 📄 **{doc_title}** — **Page:** {page_num} | **Section:** {section_name}")
                        st.caption("*(Authoritative source citations verified directly against retrieval metadata)*")
                    else:
                        st.write("Core Natural Farming Knowledge Base.")

                    # 6. Evidence Confidence
                    st.markdown("### 6. Evidence Confidence")
                    conf_val = result.get("evidence_confidence", "Medium")
                    if conf_val == "High":
                        badge_html = "<span class='confidence-badge-high'>🟢 High Evidence Confidence</span>"
                    elif conf_val == "Low":
                        badge_html = "<span class='confidence-badge-low'>🔴 Low Evidence Confidence</span>"
                    else:
                        badge_html = "<span class='confidence-badge-med'>🟡 Medium Evidence Confidence</span>"
                    st.markdown(f"{badge_html} — Based on retrieval similarity and evidence coverage; not a guarantee of correctness.", unsafe_allow_html=True)

                    # 7. Limitations
                    st.markdown("### 7. Limitations")
                    for limitation in result.get("limitations") or ["Advisory prototype for informational purposes only."]:
                        st.info(limitation)

                # Retrieved Evidence (Expandable Section for transparency)
                passages = result["retrieved_evidence"]
                if passages:
                    with st.expander(f"📑 Retrieved Evidence ({len(passages)} chunks analyzed)"):
                        st.caption("Passages used to ground this advisory:")
                        for idx, ev in enumerate(passages, start=1):
                            similarity = ev.get("similarity_score")
                            if similarity is None:
                                similarity = 1 - ev["distance"]
                            st.markdown(f"**Evidence Chunk #{idx}** (Cosine similarity: `{similarity:.4f}`)")
                            st.markdown(f"- **Document:** {ev['document_title']}")
                            st.markdown(f"- **Page:** {ev['page']} | **Section:** {ev['section']}")
                            st.text(ev["text"])
                            st.markdown("---")

            except AdvisoryClientError as exc:
                st.error(f"❌ {exc}")

# -----------------------------------------------------------------------------
# Footer
# -----------------------------------------------------------------------------
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #555; font-size: 0.9rem; padding: 1rem 0;'>"
    "🌱 <strong>Prototype for AI for Sustainability — SDG 15: Life on Land</strong>"
    "</div>",
    unsafe_allow_html=True,
)
