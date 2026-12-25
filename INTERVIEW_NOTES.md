# SIF Precursor Detection System: Interview Preparation Guide

A technical reference containing 10 key architectural questions and answers about the **SIF Precursor Detection Agentic AI System**.

---

### Q1: What is the Energy-Based Safety Paradigm, and why is it superior to traditional incident reporting?
**Answer:**
Traditional safety reporting suffers from an outcome bias: it asks *"Was anyone hurt?"* If an ironworker slips while walking unclipped along an elevated 28ft steel girder but regains balance, traditional reporting often logs it as a minor zero-injury near-miss and ignores it.

The **Energy-Based Safety Approach** (grounded in William Haddon's Energy Damage Model and Dr. Matthew Hallowell's research at the Construction Safety Research Alliance) replaces outcome bias with physical hazard principles. It asks two questions:
1. **Was high energy present?** (Gravity $>6\text{ ft}$, electrical $>50\text{V}$, pressure $>100\text{ PSI}$, unguarded mechanical pinch points, toxic chemicals).
2. **Was the direct barrier/control absent, failed, or bypassed?**

If both are true, the event is classified as a **SIF Precursor (Serious Injury or Fatality Precursor)**. The potential outcome is catastrophic regardless of whether the worker got lucky. Evaluating potential energy rather than actual consequence allows organizations to intervene before a fatality occurs.

---

### Q2: Why use a multi-agent LangGraph orchestration rather than a single large prompt?
**Answer:**
A monolithic prompt attempting to clean text, extract entities, identify hazards, query citations, detect site trends, calculate risk, and draft actions suffers from:
- **High Hallucination Rates:** LLMs conflate regulation section numbers and fail on strict math calculations.
- **No Modular Error Handling:** If citation lookup fails, the entire analysis fails.
- **No Native State Persistence:** You cannot easily pause execution mid-pipeline for human governance.

LangGraph provides:
- **Separation of Concerns:** Each node is a specialized agent (Intake, Classifier, Pattern, Risk, Action) with defined Pydantic input/output contracts.
- **Deterministic Branching:** Non-SIF reports skip straight to storage; high-risk cases pause at an approval node.
- **Execution State Checkpointing:** Using `SqliteSaver`, graph state is snapshotted per thread. The pipeline can pause at `interrupt()` and resume hours later when an EHS director signs off in Streamlit.

---

### Q3: Why did you implement RAG with ChromaDB rather than having the LLM generate citations directly?
**Answer:**
LLMs are notorious for hallucinating regulatory numbers—generating convincing citations like `29 CFR 1926.852(k)(4)` that do not exist or do not apply. 

In industrial compliance, hallucinated legal citations create severe liability. With **RAG (Retrieval-Augmented Generation)**:
1. Grounded Source of Truth: ChromaDB stores chunked OSHA 1910/1926 standards and company SOPs embedded with `all-MiniLM-L6-v2`.
2. Strict Retrieval: The classifier queries the vector store with the report description and failed control, attaching genuine citations with document title, section ID, and relevance score.
3. Fallback Guardrail: If no standard meets the cosine similarity threshold, the retriever explicitly reports `"No matching standard found"` rather than fabricating a citation.

---

### Q4: Why is the risk scoring formula deterministic rather than an LLM guess?
**Answer:**
LLM-generated risk scores (e.g. asking the Gemini API, or optional Claude provider, to "rate risk from 1 to 100") suffer from stochastic variance: identical incident descriptions can yield scores of 45, 68, or 85 depending on temperature and phrasing. Furthermore, "black-box" scores cannot be justified to safety auditors or OSHA inspectors.

We built a **transparent, deterministic formula**:
$$\text{Score} = W_{\text{energy}} \times F_{\text{control}} \times M_{\text{recurrence}} \times (0.5 + 0.5 \times C_{\text{confidence}}) \times 100$$
- $W_{\text{energy}} \in [0.10, 1.00]$: High-energy sources (Gravity, Electrical) receive highest severity.
- $F_{\text{control}} \in [0.15, 1.00]$: Absent or defeated controls receive maximum factor.
- $M_{\text{recurrence}} \in [1.00, 1.50]$: Repeat clusters at the same site scale the score upward.
- $C_{\text{confidence}} \in [0.50, 1.00]$: Model classification confidence scale.

Every factor is logged with an itemized explanation, ensuring auditability and allowing EHS leaders to tune weights in `app/config.py`.

---

### Q5: How does Human-in-the-Loop (HITL) approval work in LangGraph?
**Answer:**
Autonomous AI should never unilaterally issue stop-work orders or mandate capital-intensive engineering modifications. 

1. **Interrupt Point:** If the deterministic risk score is $\ge 50.0$ (High or Critical), the graph routes to the `approval_node` and triggers `interrupt(payload)`.
2. **State Suspension:** LangGraph suspends execution and snapshots state to `data/graph_checkpoints.db`. In the SQLite database, the report status is recorded as `Pending`.
3. **Approval Queue:** Safety officers see pending items in the Streamlit Approval Queue with citations, hazard summaries, and draft actions.
4. **Resumption:** When the officer clicks **Approve**, **Reject**, or **Edit**, `resume_report()` invokes `graph.invoke(Command(resume=payload), config)`.
5. **Conditional Branching:** If `Rejected`, the graph skips action generation and marks the case closed. If `Approved` or `Edited`, the Action agent releases the action plan.
6. **Immutable Audit Log:** Every decision, timestamp, reviewer identity, and note is written to `approval_audit_log`.

---

### Q6: How does the Pattern Detection Agent identify recurring hazard clusters?
**Answer:**
Near-misses frequently cluster before a fatal event (e.g., three fall-protection near-misses at "Site B" over four weeks). The Pattern Detection Agent uses a **hybrid approach**:
1. **Relational SQL Queries:** Filters reports sharing the same site and energy category within a 30-day moving window (`query_past_reports_by_site`).
2. **Dense Vector Search:** Embeds the current incident narrative and queries the ChromaDB collection `near_miss_reports` for semantic similarity across historical text.
3. **Cluster Threshold:** If 2 or more related reports are identified, `pattern_detected = True`, linking the report IDs and elevating the recurrence multiplier ($M_{\text{recurrence}}$) in the risk equation.

---

### Q7: How did you evaluate the system, and what were the results?
**Answer:**
We established a 60-report gold benchmark set (`data/gold/gold_set.csv`) covering:
- 40% positive SIF precursors across 10 high-energy hazards (Gravity, Electrical, Pressure, Chemical, Mechanical, Motion, Thermal, Radiation, Biological, Sound).
- 60% negative minor events (paper cuts, flat surface slips, small debris, broken brooms).
- Repeating site clusters (Site B, Plant Alpha) and messy/incomplete field reports.

Evaluation (`eval/run_eval.py`) computes:
- SIF Precursor Detection: Precision, Recall, F1 score.
- Confusion Matrix: Visualized and exported to `eval/results/confusion_matrix.png`.
- Energy-Type Classification Accuracy: Percentage of positive SIF precursors with the correct high-energy label.
- In mock deterministic mode, the rule-based engine achieves 100% precision and recall (24/24 SIF precursors, 36/36 non-SIF events). Target on live Gemini API (with Anthropic remaining an optional provider) is $\ge 0.85$ F1.

---

### Q8: How does the system handle errors, malformed text, and infinite loops?
**Answer:**
Industrial field text is notoriously informal, incomplete, and noisy.
- **Intake Resilience:** The Intake Agent uses regex and LLM extraction to identify site, date, and task while flagging missing data in `missing_fields` without crashing.
- **Graph Step Limiting:** Every node increments `step_count`. If `step_count > 15`, the graph exits gracefully to storage to prevent circular routing.
- **Node-Level Fallbacks:** Each node is wrapped in try/except blocks. If a node fails, it logs an error with a timestamp, assigns a conservative fallback (marking the report for manual review), and continues.
- **Idempotency:** All database inserts use upserts (`filter_by(report_id).first()`), ensuring re-running seed or analysis scripts never generates duplicate records.

---

### Q9: What are the primary limitations of the current implementation?
**Answer:**
1. **Summarized Standards:** OSHA standards in `data/osha/` are paraphrased summaries rather than binding legal statutes. The tool assists safety professionals but does not replace legal counsel.
2. **Synthetic Data:** The system is evaluated on 60 curated synthetic near-misses; real-world industrial reports often feature heavy jargon, acronyms, and multilingual entries (e.g., Spanish/English mix on construction sites).
3. **Decision Support Only:** The system does not directly trigger physical IoT lockouts or issue regulatory filings without human review.

---

### Q10: If you had another month to work on this, what would you build next?
**Answer:**
1. **Multimodal Computer Vision:** Ingest jobsite security camera frames and smartphone photos using vision-language models (e.g., Gemini API Vision, or optional Claude Vision) to detect unclipped lanyards or missing machine guards directly from images.
2. **Enterprise Integrations:** Webhook connectors to ingest near-misses directly from EHS enterprise systems (Procore, Intelex, Enablon, Cority).
3. **Active Learning Feedback Loop:** When a safety officer selects **Edit** in the Approval Queue, use those modified actions as dynamic few-shot examples for the Action Agent.
4. **Distributed Production Infrastructure:** Replace SQLite with PostgreSQL + `pgvector` for scalable vector and relational queries, orchestrated via Celery or Temporal.

