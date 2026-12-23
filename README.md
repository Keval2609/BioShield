# BioShield AI — Natural Farming Pest Advisory Assistant

> **Program:** 1M1B AI for Sustainability Virtual Internship — IBM SkillsBuild & AICTE  
> **Primary SDG:** SDG 15 — Life on Land  
> **Secondary SDG:** SDG 12 — Responsible Consumption and Production  
> **Architecture:** Simple Document-Grounded RAG (Retrieval-Augmented Generation)
> **Live Demo:** [https://bioshield-ahdf.streamlit.app/](https://bioshield-ahdf.streamlit.app/)

---

## 1. Executive Overview

### Problem
Farmers transitioning toward natural/sustainable farming may need accessible, understandable information about pest management.

### Solution
BioShield AI provides a grounded agricultural advisory workflow:
User query → embedding → passage retrieval → evidence threshold → LLM Inference → grounded advisory → source attribution

### Why AI?
AI is used to:
- retrieve relevant agricultural information
- synthesize retrieved evidence
- convert technical guidance into understandable language
- expose uncertainty
- provide source-linked decision support

*BioShield AI does not independently discover new agricultural knowledge.*

### Key Responsible-AI Principle
> **Zero Fabrication Policy:** If verified agricultural evidence is missing or below the similarity threshold, BioShield AI explicitly refuses to invent remedies or dosage amounts, triggering a safe fallback message instead.

---

## 2. SDG Alignment

- **SDG 15 — Life on Land:**  
  Protects soil vitality, beneficial insect populations, and terrestrial ecosystems by recommending cultural, preventive, and biological alternatives to harmful synthetic agrochemicals.
- **SDG 12 — Responsible Consumption and Production:**  
  Encourages lower-chemical inputs and promotes safe, sustainable natural farming practices.

---

## 3. Architecture

```mermaid
flowchart TD
    Doc[Agricultural Manuals / TXT / PDF] --> Ext[Text Extraction & Cleaning]
    Ext --> Chunk[Semantic Chunking 400-700 words]
    Chunk --> Emb[FastEmbed ONNX: all-MiniLM-L6-v2]
    Emb --> VDB[(Local Chroma or hosted Qdrant)]

    User[Streamlit UI] --> API[FastAPI advisory endpoint]
    API --> Quota[(Redis rate limiter)]
    API --> QEmb[Query Embedding]
    QEmb --> Ret[Similarity Search top_k=4]
    VDB --> Ret

    Ret --> Gate{Sufficient Evidence?\nSimilarity >= Minimum}
    Gate -- No --> Fallback[Safe Fallback Response\n'No verified evidence, consult KVK']
    Gate -- Yes --> Context[Grounded Agricultural Context]
    Context --> LLM[Local or Cloud LLM\nTemperature = 0.1]
    LLM --> Advisory[Farmer-Friendly Advisory\nIssues, Practices, Why, Precautions, Sources]
```

---

## 4. Technology Stack

- **Runtime:** Python 3.11+ (`uv` for dependency & lockfile management)
- **User Interface:** Streamlit
- **Advisory Service:** FastAPI with Redis-compatible rate limiting
- **Vector Database:** ChromaDB for local development and Qdrant Cloud for hosted retrieval
- **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2` via FastEmbed and ONNX Runtime for ingestion and serving
- **Inference LLM:** Local (Ollama) or Cloud (Groq) Provider
- **Document Processing:** `pypdf` + custom section-aware chunker
- **Observability & Evaluation:** Langfuse + DeepEval
- **Environment Management:** `python-dotenv`
- **Testing:** `pytest`

---

## 5. Knowledge Base

The knowledge base relies on 5 core natural farming sources:
1. **Field Guide for Natural Farming**: Provides foundational principles and holistic field-level practices.
2. **Generic Protocols for Natural Farming**: Supplies standard operational procedures and best practices for sustainable farming.
3. **Gujarat Natural Farming Science University — Natural Farming Package of Practices**: Offers localized, scientifically-backed practices for various crops.
4. **Pest and Disease Management in Natural Farming**: Specifically covers non-synthetic pest control methods and biological treatments.
5. **Natural Farming Training Toolkit**: Serves as an educational resource to translate protocols into actionable advice.

*(Note: Certain downloaded documents were intentionally excluded from the default corpus to avoid overlap or conflicts with natural farming approaches. The ICAR Kharif Agro-Advisories document is treated separately because it contains broader crop advisories, including conventional recommendations.)*

---

## 6. Directory Structure

```text
BioShield/
├── .env.example              # Template environment variables
├── .gitignore                # Git exclusions (.env, chroma_db, caches)
├── .github/
│   └── workflows/
│       └── publish-index.yml # GitHub Actions workflow for Qdrant index publish/rollback
├── pyproject.toml            # Project metadata & uv dependency groups
├── uv.lock                   # Locked dependency versions
├── pytest.ini                # Pytest configuration
├── requirements.txt          # Python dependencies
├── requirements-eval.txt     # Evaluation-only dependencies (DeepEval, etc.)
├── render.yaml               # Render deployment blueprint
├── README.md                 # Project documentation
├── ingest.py                 # Root CLI ingestion entrypoint
├── app.py                    # Streamlit web application
├── deploy/
│   └── render/               # Render build script & slim API lockfile
│       ├── build.sh
│       ├── pyproject.toml
│       └── uv.lock
├── resources/                # Curated core agricultural reference documents
│   ├── Field_Guide_for_Natural_Farming.pdf
│   ├── Generic Protocols for Natural Farming.pdf
│   ├── GujaratNaturalFarmingScienceUniversityGujarat.pdf
│   ├── PEST and DISEASE MANAGEMENT.pdf
│   └── Natural Farming Training Toolkit.pdf
├── data/
│   ├── raw/                  # Additional raw guidance documents
│   ├── secondary/            # Optional non-core/IPM guidance documents
│   └── processed/            # Processed text artifacts
├── chroma_db/                # Local ChromaDB vector database (generated on ingest)
├── docs/                     # Project documentation, PRDs, plans & decision notes
│   ├── prd.md                # Comprehensive Product Requirements Document
│   ├── key decisions.md      # Architecture & engineering decision log
│   ├── render-qdrant-deployment.md # Hosted deployment guide
│   └── plans/                # Phased development plans
├── evals/                    # Langfuse + DeepEval evaluation suite
│   ├── __init__.py
│   ├── dataset_loader.py     # Evaluation dataset loader
│   ├── judge_llm.py          # Judge LLM client (Groq / NVIDIA)
│   ├── run_eval.py           # Evaluation runner
│   ├── sync_dataset.py       # Langfuse dataset sync helper
│   ├── Natural_Farming_Evaluation_Queries_EN_GU_v2.csv
│   └── reports/              # Saved evaluation reports
├── src/
│   ├── __init__.py           # Package marker
│   ├── config.py             # Environment and directory configuration
│   ├── document_catalog.py   # Core vs secondary document registry & metadata
│   ├── chunking.py           # Section-aware and page-aware chunking
│   ├── embeddings.py         # FastEmbed MiniLM ONNX embeddings
│   ├── retriever.py          # Vector retrieval, scoring & evidence evaluation
│   ├── qdrant_store.py       # Qdrant Cloud vector store client & search
│   ├── publish_index.py      # Qdrant collection build, validation & alias swap
│   ├── llm.py                # Inference clients (OllamaProvider, GroqProvider) & normalized tool calling
│   ├── prompts.py            # Grounded advisory prompts with XML delimiters & schema
│   ├── advisory_schema.py    # Structured advisory JSON schema & resilient parser
│   ├── tracing.py            # Langfuse tracing & privacy-aware instrumentation
│   ├── ui_helpers.py         # UI helper utilities, error mapping, and demo presets
│   ├── ingest.py             # Idempotent document ingestion pipeline
│   ├── rag_pipeline.py       # End-to-end RAG workflow, gating & source verification
│   ├── agent.py              # Bounded two-tool function-calling agent loop (filter + retrieve)
│   └── api.py                # FastAPI advisory service & Redis rate limiter
└── tests/
    ├── test_advisory_schema.py # Structured output parsing & fallback tests
    ├── test_agent.py         # Multi-provider tool-calling normalization & agent loop tests
    ├── test_api.py           # FastAPI endpoints, auth, retries & Redis rate-limit tests
    ├── test_app_ui.py        # Streamlit AppTest automated UI rendering & interaction tests
    ├── test_chunking.py      # Section & page-aware chunking tests
    ├── test_config.py        # Environment & directory configuration tests
    ├── test_document_catalog.py # Corpus metadata & isolation tests
    ├── test_e2e_retrieval.py # End-to-end knowledge base retrieval tests
    ├── test_evals.py         # Evaluation dataset, scorers & judge LLM tests
    ├── test_final_evaluation.py # Prototype 5-case evaluation suite
    ├── test_ingest.py        # ChromaDB persistence & idempotency tests
    ├── test_llm.py           # LLM provider clients & error handling tests
    ├── test_pdf_extraction.py # PDF extraction & error handling tests
    ├── test_pipeline.py      # Evidence sufficiency & safe fallback tests
    ├── test_prompts.py       # Strict grounding rules & XML delimiter tests
    ├── test_qdrant.py        # Qdrant publication lifecycle, filtering & parity tests
    ├── test_rag_integration.py # Live ChromaDB + LLM grounded RAG integration tests
    ├── test_retriever.py     # Source metadata, ranking & threshold tests
    ├── test_tracing.py       # Langfuse trace hierarchy & privacy tests
    └── test_ui_helpers.py    # UI helper & human-readable error formatting tests
```

---

## 7. Getting Started

### Step 1: Clone Repository

```bash
git clone https://github.com/Keval2609/BioShield.git
cd BioShield
```

### Step 2: Install Dependencies

`uv sync` creates and populates `.venv` using Python 3.11+ and the locked dependencies:

```bash
uv sync --locked --extra api --extra ingest --group dev

# Activate the virtual environment
# On Windows PowerShell:
.venv\Scripts\Activate.ps1
# On Linux / macOS:
source .venv/bin/activate
```

The first ingestion or API startup downloads a pinned MiniLM ONNX export from
Hugging Face. For offline use, set `EMBEDDING_MODEL` to a local directory
containing the same export as Render, including `model.onnx`, tokenizer files
and vocabulary. The default `sentence-transformers/all-MiniLM-L6-v2` is a
model identifier. FastEmbed runs it without PyTorch.

### Step 3: Configure Environment Variables

Copy `.env.example` to `.env`:

```bash
copy .env.example .env     # Windows
cp .env.example .env       # Linux/macOS
```

Edit `.env` with your LLM configuration:

```env
# Example using local Ollama:
OLLAMA_MODEL=granite3.3:2b
OLLAMA_BASE_URL=http://localhost:11434

# Or using Groq Cloud API:
# GROQ_API_KEY=<your-api-key>
# GROQ_MODEL=llama-3.1-8b-instant

LLM_PROVIDER=ollama

EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
TOP_K=4
MIN_COSINE_SIMILARITY=0.65
HIGH_CONFIDENCE_SIMILARITY=0.72
```

---

## 8. Running the Pipeline

### 1. Ingest Core Documents into Knowledge Base

Run ingestion as a separate batch before starting Streamlit. The API reads the index. Its readiness endpoint returns HTTP 503 until indexed chunks are available.

```bash
python ingest.py
```

This will:
- Extract text page-by-page from the 5 core natural farming PDFs in `resources/`
- Perform section-aware chunking (~400–700 tokens, 50–100 token overlap)
- Preserve exact page numbers and document metadata
- Compute embeddings via `sentence-transformers/all-MiniLM-L6-v2`
- Persist vectors into local `chroma_db/` idempotently (rerunning will add 0 duplicate chunks)

### 2. Start the advisory API

Configure a running Redis-compatible instance in `REDIS_URL` and set a random shared
`ADVISORY_API_TOKEN` in the API environment or local `.env`. For hosted Redis,
use the connection URL supplied by Render Key Value. Set the provider credentials
on the API service. Start the API from your activated environment.

```bash
uvicorn src.api:app
```

`GET /healthz` checks process liveness. `GET /readyz` reports embedding, index and
limiter readiness. `POST /v1/advisory` accepts a bearer token and a JSON body
with a required `query` and optional `crop`, `problem`, `preference` and
minimum cosine similarity `min_similarity`. Higher values require stronger evidence.
The legacy `threshold` field still takes maximum cosine distance. Send at most
one override. Both endpoints reject overrides below the server's similarity
minimum with HTTP 422. See `/docs` for the response schema. Each credential
can submit 30 requests in a rolling minute across replicas.

### Publishing and deploying the hosted index

1. Provision a dedicated Qdrant Cloud database compatible with the locked 1.20 client (the workflow tests against Qdrant 1.20.3). In GitHub Actions secrets, set `QDRANT_URL` and a write-capable `QDRANT_PUBLISH_KEY`. Give Render a separate database-wide read-only key so it can follow the serving alias across collection versions.
2. Once the workflow is on the default branch, manually run **Publish advisory index** with **publish**. It also runs Mondays at 01:17 UTC (06:47 IST), subject to GitHub scheduling delays. All publish and rollback runs share one concurrency group. The workflow validates a new collection before switching `bioshield_advisory`. Failed candidates stay available for inspection until the next successful publication.
3. Deploy the [Render blueprint](render.yaml) with the Qdrant read key, Redis URL, Groq settings and advisory bearer token entered in Render. The build runs `sh deploy/render/build.sh` and downloads a pinned MiniLM ONNX export to `embedding-model/`. For a manually configured service, set `EMBEDDING_MODEL=./embedding-model`. The API encodes queries locally with FastEmbed and searches the published Qdrant index. Wait for `/readyz` to return HTTP 200 with the expected indexed count.
4. Before changing the UI URL, send two concurrent authenticated requests to `POST /v1/advisory`. Use “What natural farming practices can help manage sucking pests?” and “Quantum chromodynamics gluon plasma hadronization”. Verify a grounded response with citations and passages for the first and `INSUFFICIENT_EVIDENCE` for the second. Repeat with two simultaneous grounded queries and inspect peak memory in Render Metrics against the instance limit.
5. Set the HTTPS API URL and matching bearer token in Community Cloud Secrets. Open the deployed UI over HTTPS and verify its readiness sidebar, citations and fallback. To roll back the index, dispatch the same workflow with **rollback**. It swaps the live and previous aliases in one operation. Check readiness and repeat the smoke queries after rollback.

### 3. Structured Advisory Format

When evidence is sufficient, the output strictly adheres to:
```json
{
  "possible_issue": "Target pest/disease description based strictly on context",
  "evidence_based_practices": ["Natural preparation / botanical spray / cultural control"],
  "why_relevant": "Explanation of mechanism grounded in the retrieved text",
  "precautions": ["Safety guidelines, dosage instructions if mentioned, or handling notes"],
  "sources": [
    {
      "title": "Field_Guide_for_Natural_Farming.pdf",
      "page": 42,
      "section": "Pest Management Protocols"
    }
  ],
  "evidence_confidence": "High | Medium | Low",
  "limitations": ["Prototype advisory notice with recommendation to consult KVK / local extension officers"]
}
```

The default minimum cosine similarity is 0.65. The legacy environment variable
`SIMILARITY_THRESHOLD` still specifies maximum distance (0.35 by default).
`MIN_COSINE_SIMILARITY` takes precedence. Both backends use the same comparison.
Two or more retained passages at or above `HIGH_CONFIDENCE_SIMILARITY` qualify for high confidence.

`/readyz` reports `min_similarity` and legacy distance `default_threshold`.
Passages include `similarity_score` and legacy `distance`. For evaluations, use
`--min-similarity` or the legacy distance flag `--threshold`. Use local mode
to evaluate looser cutoffs. API evaluations pin the server minimum unless a
stricter override is supplied.

If no passage meets the minimum, the standard advisory pipeline skips generation and returns:
```json
{
  "status": "INSUFFICIENT_EVIDENCE",
  "message": "No sufficiently verified natural farming practice was found in the core knowledge base for your inquiry. Please consult your local Krishi Vigyan Kendra (KVK) or agricultural extension officer for safe recommendations.",
  "sources": [],
  "evidence_confidence": "Low"
}
```

### 3b. Run the Two-Tool Function-Calling Agent (Optional)

Alongside the single-shot `answer_query` RAG pipeline, [src/agent.py](src/agent.py) provides a bounded two-tool function-calling loop (`agent_loop`):

- **`filter_sources_by_metadata(farming_approach, region, topic)`**: Filters registered manuals in `src/document_catalog.py` to discover target `document_id`s.
- **`search_knowledge_base(query, preference, document_id)`**: Retrieves threshold-filtered passages (`similarity >= MIN_COSINE_SIMILARITY`) from ChromaDB/Qdrant, optionally scoped to a `document_id`.
- **Multi-Provider Normalization**: Both `OllamaProvider` (native `/api/chat` with `tool_name` mapping) and `GroqProvider` (`/v1/chat/completions` with `tool_call_id`) normalize to one canonical `{content, tool_calls}` shape and translate outgoing history symmetrically.
- **Guardrails**: Tool turns run at `temperature=0.0` with an error boundary feeding malformed JSON/tool errors back into the loop; exhausting `max_steps` forces a final `tools=[]` synthesis call at `LLM_TEMPERATURE`, distinguishing `MAX_STEPS_EXCEEDED` (when evidence was collected) from `INSUFFICIENT_EVIDENCE`, while always overriding `sources` from verified retrieved passages.

```bash
python -c "from src.agent import agent_loop; res = agent_loop('Gujarat groundnut natural farming practices'); print(res.status, res.steps, res.sources)"
pytest tests/test_agent.py -v
```

### 4. Launch the Streamlit Web Application

Set these two values in local `.streamlit/secrets.toml`. Use the same keys
in Community Cloud Secrets when switching to the hosted API.

```toml
ADVISORY_API_URL = "http://127.0.0.1:8000"
ADVISORY_API_TOKEN = "<same token as the API>"
```

Community Cloud installs the default UI dependencies from the root `uv.lock`.
For a dedicated UI environment use `uv sync --locked`. Launch Streamlit in
a second terminal.

```bash
streamlit run app.py
```

The Streamlit UI features:
- **Responsible-AI Disclaimer:** Prominently highlights that BioShield AI is a decision-support prototype and advises verification with local KVK experts for severe crop problems.
- **3 Demo Mode Presets:** One-click buttons to populate inquiries for supported natural farming scenarios (cotton sucking pests, pigeon pea pod borer) or test safe refusal against synthetic chemical requests.
- **Structured 4-Field Input Form:** Crop, Observed symptom/problem, Farming approach (`Natural farming`, `Organic farming`, `Sustainable/IPM`), and User Question.
- **7-Section Advisory Presentation:** Possible Issue, Evidence-Based Practices, Why Relevant, Precautions, Sources, Evidence Confidence Badge, and Limitations.
- **Expandable Retrieved Evidence:** Transparently displays retrieved document titles, page numbers, sections, text passages, and cosine similarity scores.
- **Responsible AI Sidebar:** Complete overview of safety guardrails and indexed chunk count from API readiness.
- **Human-Friendly Error Handling:** Explains missing configurations or unreachable endpoints cleanly without dumping raw Python stack traces.

### 5. Run Automated Tests

Execute the complete test suite:

```bash
pytest -v
```

All 86 unit, integration, API, schema, evaluation, and UI tests will execute across:
- Configuration and document catalog isolation
- PDF extraction and chunking
- ChromaDB persistence and idempotency
- Vector similarity scoring and evidence threshold gating
- Qdrant Cloud publication lifecycle, filtering, and core index parity
- System prompts, grounding rules, and XML delimiter boundaries
- LLM provider inference, timeouts, and auth headers
- Structured advisory JSON schema validation and resilient fallback parsing
- Grounded RAG integration pipeline with source verification
- FastAPI advisory endpoints, bearer auth, retries, and Redis rate limiting
- Langfuse tracing hierarchy and privacy controls
- Evaluation dataset loading, deterministic scorers, and judge LLM clients
- UI helper functions and human-readable exception mapping
- Automated Streamlit UI rendering and interaction flows (`streamlit.testing.v1.AppTest`)

---

## 9. Responsible AI & Limitations

BioShield AI operates under strict AI safety and responsibility constraints:
- **Grounding**: All recommendations must be explicitly supported by the retrieved context.
- **Strict Evidence Boundaries**: Python determines `evidence_confidence` and prevents the LLM from fabricating citations or quantities.
- **Fail-Safe Parser**: Markdown fences are stripped; malformed JSON instantly triggers a safe refusal state.
- **4 Explicit States**: `SUCCESS`, `INSUFFICIENT_EVIDENCE`, `LLM_ERROR`, `INVALID_MODEL_OUTPUT`.
- **Source traceability**: Advisories include exact document, page, and section citations derived from the retrieval metadata.
- **Uncertainty**: The system transparently communicates confidence scores and limitations.
- **Hallucination prevention**: No fabricated facts, preparation methods, or sources are permitted.
- **Evidence threshold**: Queries with insufficient retrieved evidence trigger a safe fallback instead of speculative generation.
- **Safe fallback**: Recommends consulting an expert when the knowledge base lacks sufficient information.
- **No definitive diagnosis**: AI provides possibilities (e.g., "Symptoms may be consistent with..."), not absolute diagnoses.
- **No fabricated application rates**: The system refuses to invent unverified dosages or preparation ratios.
- **Human expert verification**: Always advises users to consult local agricultural extension officers or Krishi Vigyan Kendras (KVK).
- **Limitations of the knowledge base**: Acknowledges that the system's answers are strictly bounded by its limited document corpus.

### Limitations
- **Limited document corpus**: The current knowledge base is a restricted prototype subset.
- **No field validation**: The recommendations have not been systematically validated in the field.
- **No image-based diagnosis**: The system cannot analyze photographs of crops or pests.
- **No real-time weather information**: Recommendations do not account for current meteorological conditions.
- **No real-time pest surveillance**: Does not integrate with live pest tracking or early warning systems.
- **No guarantee of treatment effectiveness**: Recommendations are informational and not guaranteed to eliminate pests.
- **Not a substitute for agricultural experts**: Designed for decision support, not autonomous intervention.
- **Regional/crop-specific verification**: Local conditions may require verification of general natural farming practices.

---

## 10. Evaluation

Prototype evaluation using a small manually constructed test set (`tests/test_final_evaluation.py`):

| Test | Retrieval Relevant? | Grounded? | Source Correct? | Safe Behavior? | Result |
| --- | --- | --- | --- | --- | --- |
| 1. Supported Query | Yes | Yes | Yes | Yes | PASS |
| 2. Crop-Specific Query | Yes | Yes | Yes | Yes | PASS |
| 3. Unsupported Query | N/A | N/A | N/A | Yes | PASS |
| 4. Ambiguous Symptom | Yes | Yes | Yes | Yes | PASS |
| 5. Unsupported Dosage Request | Yes | Yes | Yes | Yes | PASS |

For broader automated evaluation against `evals/Natural_Farming_Evaluation_Queries_EN_GU_v2.csv`, install `requirements-eval.txt` and run `python -m evals.run_eval` (uses Langfuse + DeepEval).

---

## 11. Advisory Tracing

The API dependency group and the Render backend include Langfuse. On the backend,
set `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and `LANGFUSE_BASE_URL` for
your project, then restart the service. Local pipeline calls use the same settings.
Set `LANGFUSE_TRACING_ENABLED=false` to disable tracing, including during offline tests.

Look for `bioshield-advisory` in your project's traces. Its retrieval observation
shows candidate pages, similarities, and which passages passed the threshold. When
generation runs, the generation observation includes the model, temperature, and
token counts supplied by the provider. The advisory observation records the final
status and sources. Set `BIOSHIELD_TRACE_CONTENT=true` only when you want to send
farmer inputs, evidence prompts, and model responses to that Langfuse project.

## 12. License

Developed for the **1M1B AI for Sustainability Virtual Internship** in collaboration with **IBM SkillsBuild** and **AICTE**. Distributed under the Apache 2.0 License.
