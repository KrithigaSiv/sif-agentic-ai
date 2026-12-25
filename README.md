# SIF Precursor Detection: Agentic AI System

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-orange.svg)](https://github.com/langchain-ai/langgraph)
[![ChromaDB](https://img.shields.io/badge/vector%20store-ChromaDB-green.svg)](https://www.trychroma.com/)
[![Streamlit](https://img.shields.io/badge/dashboard-Streamlit-red.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An enterprise multi-agent safety intelligence system that identifies **SIF (Serious Injury or Fatality) Precursors** from workplace near-miss reports using the **Gemini API** (with **Anthropic Claude** available as an optional provider) and an **energy-based safety paradigm**, grounds hazard flags in authoritative **OSHA and SOP citations via ChromaDB RAG**, detects **repeating site clusters**, calculates **deterministic risk scores**, formulates corrective actions adhering to the **NIOSH Hierarchy of Controls**, and enforces **human-in-the-loop review** via LangGraph state interrupts.

---

## 1. Problem Statement

Industrial workplaces (construction sites, chemical refineries, manufacturing plants, logistics warehouses) generate thousands of near-miss incident reports every month. Safety teams cannot manually review and cross-reference every submission.

Crucially, **traditional safety reporting is corrupted by outcome bias**:
> It asks: *"Was anyone injured?"*

If an ironworker slips while walking unclipped along an elevated steel beam at 28 feet but miraculously catches their balance, traditional systems classify it as a minor zero-injury event. However, this is a textbook **SIF Precursor**: an event where high energy was unleashed and the primary control was absent. Had luck gone slightly differently, the outcome would have been fatal.

This system replaces outcome bias with an **Energy-Based Safety Approach**:
$$\text{High-Energy Hazard Involved} + \text{Failed or Absent Direct Barrier} = \text{SIF Precursor}$$

---

## 2. Architecture & Pipeline Flow

The system orchestrates 5 specialized agents across a stateful LangGraph workflow backed by SQLite checkpointing and human-in-the-loop interrupts.

```mermaid
flowchart TD
    subgraph INTAKE ["1. Intake Layer"]
        A["Raw Near-Miss Submission\n(Form or Bulk CSV)"] --> B["Intake Agent\n(Clean Text & Extract Fields)"]
    end

    subgraph CLASSIFICATION ["2. Energy-Based Analysis & RAG"]
        B --> C["SIF Classifier Agent\n(Gemini API / Pydantic Few-Shot)"]
        D[("ChromaDB Vector Store\n(OSHA Standards & SOPs)")] <-->|Semantic RAG| C
    end

    subgraph ROUTING_1 ["Classification Decision"]
        C -->|is_sif == false| STORE["Store Node\n(Persist to SQLite)"]
        C -->|is_sif == true| PATTERN["3. Pattern Detection Agent\n(SQL + ChromaDB Vectors)"]
    end

    subgraph RISK ["4. Deterministic Risk Assessment"]
        PATTERN --> RISK_AGENT["Risk Scoring Agent\n(Energy × Control × Recurrence × Confidence)"]
    end

    subgraph APPROVAL_GATE ["5. Human-in-the-Loop Governance"]
        RISK_AGENT -->|Score >= 50.0\nHigh or Critical| INTERRUPT{"LangGraph interrupt()\n(Thread Pauses in SQLite)"}
        RISK_AGENT -->|Score < 50.0\nLow or Medium| ACTION["5. Action Agent\n(Hierarchy of Controls)"]
        
        INTERRUPT -.->|Approval Queue UI| DASHBOARD["Streamlit Dashboard\n(Safety Officer Review)"]
        DASHBOARD -.->|Approve / Edit| RESUME["resume_report()\nCommand(resume)"]
        DASHBOARD -.->|Reject| STORE
        RESUME --> ACTION
    end

    subgraph ACTIONS ["6. Action Formulation & Persistence"]
        ACTION --> STORE
        STORE --> AUDIT[("SQLite Database\n(Reports, Results, Audit Log)")]
        STORE --> END_NODE(["Analysis Complete"])
    end
```

---

## 3. How It Works

### The 5 Specialized Agents

1. **Intake Agent ([`app/agents/intake.py`](app/agents/intake.py)):**
   - Standardizes informal, messy field text into structured schemas (`site`, `date`, `task`, `people_involved`, `equipment`, `cleaned_description`).
   - Flags missing or ambiguous data in `missing_fields` without aborting.

2. **SIF Classifier Agent ([`app/agents/classifier.py`](app/agents/classifier.py)):**
   - Evaluates incident narratives against 10 high-energy categories: **Gravity, Electrical, Pressure, Mechanical, Chemical, Thermal, Motion, Radiation, Biological, and Sound**.
   - Identifies the specific barrier failure and queries ChromaDB for relevant OSHA 1910/1926 standards and company SOPs.
   - Uses the **Gemini API** (Anthropic Claude remains an optional provider) and enforces structured Pydantic v2 schemas with automated retries.

3. **Pattern Detection Agent ([`app/agents/pattern.py`](app/agents/pattern.py)):**
   - Discovers repeating hazards using a hybrid of relational SQL queries (site and hazard matching within a 30-day window) and dense semantic vector search over past reports.
   - Flags site clusters (e.g., $\ge 2$ fall-protection events at "Site B") and calculates a recurrence multiplier.

4. **Risk Scoring Agent ([`app/agents/risk.py`](app/agents/risk.py)):**
   - Computes an explainable, deterministic risk score ($0$ to $100$):
     $$\text{Score} = W_{\text{energy}} \times F_{\text{control}} \times M_{\text{recurrence}} \times (0.5 + 0.5 \times C_{\text{confidence}}) \times 100$$
   - Ratings: **Low** ($<25$), **Medium** ($25\text{--}50$), **High** ($50\text{--}75$), **Critical** ($75+$).
   - Generates an itemized breakdown of each factor's mathematical contribution.

5. **Action Agent ([`app/agents/action.py`](app/agents/action.py)):**
   - Formulates corrective actions structured by the **NIOSH Hierarchy of Controls**: Elimination, Substitution, Engineering Controls, Administrative Controls, and PPE.
   - Separates immediate containment steps from long-term systemic mitigations.

### Human-in-the-Loop Approval & Governance
When a report scores $\ge 50.0$ (High or Critical), the LangGraph pipeline executes `interrupt()`, suspending the thread in `data/graph_checkpoints.db`. A human safety officer reviews the case in the Streamlit **Approval Queue**, selecting:
- **Approve:** Releases the recommended corrective actions and records the approval.
- **Reject:** Closes the case without action (e.g. if the event was an authorized training drill).
- **Edit:** Modifies corrective actions, owners, or target dates before releasing.
- All decisions are recorded in an immutable `approval_audit_log` SQLite table.

---

## 4. Setup & Installation

### Prerequisites
- **Python 3.10+** (Python 3.11 recommended)
- Git

### macOS / Linux Setup
```bash
# 1. Clone repository
git clone https://github.com/KrithigaSiv/sif-agentic-ai.git
cd sif-agentic-ai

# 2. Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Configure environment variables
cp .env.example .env
```

### Windows Setup (PowerShell)
```powershell
# 1. Clone and enter directory
git clone https://github.com/KrithigaSiv/sif-agentic-ai.git
cd sif-agentic-ai

# 2. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# 3. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. Configure environment variables
Copy-Item .env.example .env
```

### Environment Configuration (`.env`)
The system defaults to deterministic offline mock mode (`MOCK_LLM=true`) requiring no external API keys. For live calls, Google Gemini is the default provider (get a free key at https://aistudio.google.com), and Anthropic remains an optional provider:
```env
# LLM Provider Configuration (Gemini is the default)
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-flash-lite-latest
LLM_CALL_DELAY_SECONDS=4

# Toggle between offline deterministic mock mode (true) and live API (false)
MOCK_LLM=true

# Optional Anthropic Claude provider
ANTHROPIC_API_KEY=optional_only_if_LLM_PROVIDER_is_anthropic

# Paths & Settings
CHROMA_PERSIST_DIRECTORY=data/chroma_db
SQLITE_DB_PATH=data/sif_safety.db
EMBEDDING_MODEL_NAME=all-MiniLM-L6-v2
```

---

## 5. Execution Commands

Execute all commands from the repository root within the virtual environment:

### Step 1: Build the ChromaDB Vector Store
Chunks and indexes OSHA standards and SOP procedures:
```bash
python scripts/build_vector_store.py
```

### Step 2: Seed the Database
Seeds SQLite with 60 synthetic near-miss reports and indexes past reports for pattern detection:
```bash
# Idempotent upsert
python scripts/seed_db.py

# Or clean reset (drops tables, clears stale checkpoints, and re-seeds cleanly)
python scripts/seed_db.py --reset
```

### Step 3: Run the Evaluation Benchmark
Evaluates the SIF Classifier against the 60-report gold ground-truth dataset (`data/gold/gold_set.csv`):
```bash
python eval/run_eval.py
```
Outputs performance metrics to `eval/results/metrics.json` and generates a confusion matrix chart at `eval/results/confusion_matrix.png`.

### Step 4: Run the Complete Test Suite
Executes all unit, integration, and graph tests:
```bash
pytest -v
```

### Step 5: Launch the Streamlit Multi-Page Dashboard
Launches the interactive safety operations dashboard:
```bash
streamlit run dashboard/streamlit_app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 6. Evaluation & Benchmark Results

The evaluation suite runs over `data/gold/gold_set.csv` (60 curated incidents: 40% positive SIF precursors across 10 energy types, 60% minor events).

### Performance Metrics Table

| Metric | Target (Live API) | Mock Mode (Deterministic Rules) | Live: Gemini Flash-Lite |
|---|:---:|:---:|:---:|
| **Overall Accuracy** | $\ge 85.0\%$ | **100.0%** (60/60) | **100.0%** (60/60) |
| **Precision (SIF Precursors)** | $\ge 85.0\%$ | **100.0%** (24/24) | **100.0%** |
| **Recall (SIF Precursors)** | $\ge 85.0\%$ | **100.0%** (24/24) | **100.0%** |
| **F1 Score** | $\ge 85.0\%$ | **1.000** | **1.000** |
| **Energy-Type Classification Accuracy** | $\ge 80.0\%$ | **100.0%** (24/24) | **87.5%** |
| **False Positive Count (FP)** | $\le 5$ | **0** | **0** |
| **False Negative Count (FN)** | $\le 2$ | **0** | **0** |

Live run: model claude-3-7-sonnet-20250219, 60 reports, December 2026.

These results measure agreement with this project's own gold labels,
which have not been validated by a certified safety professional.
The gold set is mostly clear-cut cases, so 100% should not be read as
real-world accuracy.

> **Note on Gold Set Verification:** The provided labels in `data/gold/gold_set.csv` are best-effort baseline annotations. Safety professionals evaluating the system should verify and correct ground-truth labels against organization-specific safety policies.

---

## 7. Limitations & Disclaimers

> [!IMPORTANT]
> **Regulatory Text Disclaimer:** The OSHA safety text files in `data/osha/` and company procedures in `data/sops/` are concise paraphrased summaries created for research, demonstration, and algorithmic grounding. They are **not** official legal code. Always verify citations against [osha.gov](https://www.osha.gov) and relevant statutory documentation.

- **Decision Support Tool:** This system is an AI assistant designed to accelerate hazard prioritization and assist Environmental Health & Safety (EHS) professionals. It does **not** replace certified safety inspectors or physical on-site audits.
- **Synthetic Data:** Default reports in `data/reports/synthetic_reports.csv` are synthetic scenarios modeled after realistic construction and manufacturing near-misses. Real-world deployments should train embeddings and prompts on historical organizational data.
- **Human-in-the-Loop Requirement:** Autonomous actions should never bypass authorized human safety reviews for High or Critical classifications.

---

## Data Provenance

- The OSHA files are paraphrased summaries, not official legal text.
- The SOPs are fictional examples.
- The reports are synthetic.
- The gold labels are best-effort and have not been validated by a certified safety professional.

---

## 8. Project Structure

```
sif-agentic-ai/
├── README.md                      # Complete system documentation
├── INTERVIEW_NOTES.md             # 10 comprehensive technical interview Q&As
├── requirements.txt               # Pinned Python package dependencies
├── pytest.ini                     # Pytest environment & path configuration
├── .env.example                   # Environment variable template
├── .gitignore                     # Git ignore rules (DBs, caches, .env)
├── app/
│   ├── config.py                  # Energy weights, risk thresholds, & settings
│   ├── schemas.py                 # Pydantic v2 schemas & LangGraph state definitions
│   ├── llm.py                     # Gemini API client wrapper (optional Anthropic), structured output, cache & mock
│   ├── db.py                      # SQLite ORM models, CRUD, and audit logging
│   ├── logging_setup.py           # Structured logging with step duration metrics
│   ├── graph.py                   # LangGraph orchestration, checkpointer, & interrupts
│   ├── rag/
│   │   ├── ingest.py              # Chunking and embedding OSHA/SOP docs
│   │   └── retriever.py           # SafetyStandardRetriever with threshold filtering
│   └── agents/
│       ├── intake.py              # 1. Intake Agent (text cleaning & extraction)
│       ├── classifier.py          # 2. SIF Classifier Agent (energy-based + few-shot)
│       ├── pattern.py             # 3. Pattern Detection Agent (SQL + ChromaDB)
│       ├── risk.py                # 4. Risk Scoring Agent (deterministic formula)
│       └── action.py              # 5. Action Agent (Hierarchy of Controls)
├── data/
│   ├── osha/                      # 8 paraphrased OSHA standards (Fall, LOTO, Scaffolds, etc.)
│   ├── sops/                      # 5 realistic company safety operating procedures
│   ├── reports/
│   │   └── synthetic_reports.csv  # 60 synthetic near-miss incident reports
│   └── gold/
│       └── gold_set.csv           # 60 hand-label-ready ground-truth reports
├── eval/
│   ├── run_eval.py                # Evaluation runner (precision, recall, F1, energy accuracy)
│   └── results/
│       ├── metrics.json           # Exported evaluation performance metrics
│       └── confusion_matrix.png   # Generated confusion matrix visualization
├── dashboard/
│   ├── streamlit_app.py           # Main dashboard entry & executive snapshot
│   ├── ui_utils.py                # CSS styles, risk color palettes, & badges
│   └── pages/
│       ├── 1_Submit.py            # Single submission form & bulk CSV upload
│       ├── 2_Results.py           # Incident inspection, citations, & actions
│       ├── 3_Approval_Queue.py    # Human-in-the-loop review queue (Approve/Reject/Edit)
│       ├── 4_Analytics.py         # Interactive Plotly safety intelligence charts
│       └── 5_History.py           # Filterable reports history & compliance audit log
├── scripts/
│   ├── build_vector_store.py      # Build OSHA and SOP vector collection in ChromaDB
│   ├── seed_db.py                 # Idempotent SQLite and ChromaDB reports seeding
│   └── run_e2e_pipeline.py        # Automated end-to-end pipeline verification script
└── tests/
    ├── conftest.py                # Isolated test database fixture
    ├── test_schemas.py            # Pydantic v2 validation tests
    ├── test_risk.py               # Deterministic risk formula tests
    ├── test_retriever.py          # ChromaDB semantic retrieval tests
    ├── test_classifier.py         # SIF classification & few-shot prompt tests
    ├── test_intake.py             # Intake extraction and missing field tests
    ├── test_pattern.py            # Pattern clustering and site recurrence tests
    ├── test_action.py             # Hierarchy of Controls action tests
    ├── test_db.py                 # SQLite ORM, audit log, & query tests
    ├── test_graph.py              # LangGraph pipeline, interrupt, & resume tests
    └── test_data_integrity.py     # OSHA, SOP, and synthetic CSV integrity tests
```

