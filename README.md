# TAT-QA Financial Diligence RAG & Agent Benchmark Lab

**Live Demo:** https://tatapp-rag-lab-m4gnee9nke6l7acqyfnwdq.streamlit.app/  
**Stack:** Python · Hybrid Retrieval · Pydantic · Streamlit · LLM APIs

A controlled evaluation lab and inspection UI comparing **Pipeline A (Baseline RAG)** against **Pipeline B (Structure-Aware Contextual Chunking + Hybrid Dense/Lexical Retrieval + Pydantic Citation & Abstention Guardrails)** over 16 hybrid table-text TAT-QA documents and a 24-case benchmark suite.

Rather than treating RAG demos as pure chat interfaces, this lab measures **retrieval hit rate, abstention accuracy, citation validity, numeric match, latency, and token cost**—and surfaces concrete failure modes alongside a bounded tool-using diligence agent.

---

## System Architecture & Evaluation Flow

```text
                        [16 Hybrid TAT-QA Docs]
                        (Tables + Narratives/Notes)
                                   │
                 ┌─────────────────┴─────────────────┐
                 ▼                                   ▼
     [Pipeline A: Baseline RAG]         [Pipeline B: Contextual + Cited RAG]
     • 500-char chunks (114 chunks)       • Contextual chunk headers + 32 chunks
     • Dense retrieval only             • Hybrid dense + lexical (0.7 / 0.3)
     • Prose answer (no schema)         • Pydantic schema (abstained, answer,
                                          citations, evidence_quote)
                 │                                   │
                 └─────────────────┬─────────────────┘
                                   ▼
                 [24-Case Eval Suite & Failure Inspector]
              (Scale, Footnote, Lookalike & Abstention Traps)
                                   │
                 ┌─────────────────┴─────────────────┐
                 ▼                                   ▼
    [4-Tab Streamlit UI (ui_app.py)]      [Bounded Diligence Agent]
    • Pre-computed report cache (Tabs 1–3) • search_corpus -> read_document
    • Zero-API-key default inspection     • calculate -> final_answer
                                         • Small Doc sandbox (~12k-char limit)

##Core Components
-Corpus & Trap Benchmark (data/corpus/, data/eval_cases.json): Extracts 16 hybrid financial table + narrative/footnote blocks from TAT-QA and pairs them with 24 evaluation cases—testing direct/multi-hop questions, scale/unit traps (thousands vs. millions), footnote caveats, lookalike citations, and unanswerable abstention traps.

-Pipeline A vs. Pipeline B:

Pipeline A (Baseline): Standard 500-character chunking (114 chunks), dense vector retrieval, and free-form prose responses without a structured citation schema.

Pipeline B (Contextual + Cited): Structure-aware contextual chunks (32 chunks) with metadata headers (doc_id, scale, section/context), 0.7 / 0.3 hybrid dense + lexical retrieval, and Pydantic-validated outputs (abstained, answer, citations, evidence_quote) enforcing empty citations when abstaining.

-Evaluator & Failure Inspector (scripts/run_eval.py, scripts/inspect_report.py): Runs resumable checkpointed evaluations across all 24 cases, saves structured JSON reports under runs/, and scores retrieval hit, abstention accuracy, citation validity, numeric accuracy, latency, and token usage.

-Bounded Diligence Agent & Streamlit UI (ui_app.py): Includes a 4-step tool-using diligence loop (search_corpus, read_document, calculate, final_answer), a Small Doc sandbox (~12k-character scope limit), and a 4-tab Streamlit interface where Tabs 1–3 (Head-to-Head Scorecard, Case & Failure Inspector, Corpus Explorer) load pre-computed reports immediately without API calls.

## Benchmark Results (`eval_report_20261203_135218.json`)

- **Retrieval Hit Rate (top-3):** Pipeline A `91.7%` (22/24) vs. Pipeline B `95.8%` (23/24) — hybrid retrieval recovered `tatqa_q_08` where dense-only missed.
- **Abstention Accuracy:** Pipeline A `87.5%` (21/24) vs. Pipeline B `95.8%` (23/24) — `100%` pass rate on unanswerable abstention traps.
- **Citation Validity:** Pipeline A `8.3%` (2/24, no structured citations) vs. Pipeline B `91.7%` (22/24) — enforced `doc_id` grounding via Pydantic.
- **Numeric Answer Match (17 numeric cases):** Pipeline A `76.5%` (13/17) vs. Pipeline B `82.4%` (14/17) — stronger accuracy on footnoted and scaled figures (`trap_footnote_02`, `tatqa_q_11`).
- **Latency & Token Cost Trade-Off:** Pipeline B averaged `17,050 ms` and `84,808` total tokens vs. Pipeline A at `9,588 ms` and `30,117` tokens (~1.8x latency and ~2.8x token cost in exchange for grounded citations and abstention safety)[cite: 10].

## Persona Scenarios & Expected Outcomes

- **`flexible_growth` (`AGREED`):** Concedes on price (`<= $2,050/mo`) and expands monthly credits (`>= 1.5M`) within a 12-month term, passing all hard caps below the escalation threshold.
- **`strict_enterprise` (`ESCALATED`):** Holds firm in the `$2,050–$2,200/mo` band with `priority_4h` SLA, triggering the gray-zone HITL boundary (`agreed_terms` remains unset until human sign-off).
- **`stubborn_low_margin` (`WALKED_AWAY`):** Refuses to drop below `$2,200/mo` or breaches credit/term floors through `max_rounds`, blocked by hard budget and term guardrails.

##Diagnosed Failure Modes & Trade-Offs
-Over-Abstention on Derivations (tatqa_q_07): Strict abstention rules prevented hallucination across traps, but caused Pipeline B to abstain (abs=False) even after retrieving the right source document (hit=True) for a multi-step derivation.

-Retrieval Recall Gap (tatqa_q_12): top_k=3 missed tatqa_12_uid_12 across both pipelines (hit=False), leading Pipeline B to answer from other retrieved documents (cit=False) rather than abstaining.

-Scale & Unit Formatting (tatqa_q_06): Converting $1,791,790 thousand into scaled prose ($1,791.8 million / ~$1.79B) is readable financially, but trips raw numeric comparisons expecting unscaled table units.

##Project Structure
tatqa-rag-lab/
├── data/
│   ├── corpus/             # 16 hybrid TAT-QA Markdown documents (tables + text)
│   └── eval_cases.json     # 24 evaluation & trap cases
├── runs/                   # Saved evaluation JSON reports (e.g., eval_report_20261203_135218.json)
├── scripts/
│   ├── prepare_tatqa_corpus.py
│   ├── run_eval.py
│   └── inspect_report.py
├── src/                    # Retrieval, chunking, pipelines A/B & diligence agent modules
├── ui_app.py               # 4-tab Streamlit scorecard, failure inspector & agent UI
└── README.md

##Key Commands
-Prepare corpus & evaluation cases: python scripts\prepare_tatqa_corpus.py --count 16

-Run 24-case head-to-head evaluation: python -m scripts.run_eval

-Inspect numeric accuracy & failure cases: python -m scripts.inspect_report --failures-only

Run Streamlit dashboard locally: streamlit run ui_app.py
