# Retrieval-vs-Guessing: TAT-QA Financial RAG & Trap Lab

A controlled evaluation lab comparing **Pipeline A (Baseline RAG)** against **Pipeline B (Structure-Aware Contextual Chunking + Hybrid Dense/Lexical Retrieval + Pydantic Citation & Abstention Guardrails)** on 16 hybrid table-text TAT-QA documents and a 24-case evaluation suite (including scale, footnote, citation lookalike, and unanswerable abstention traps).

## Why This Project Exists
Financial QA fails in predictable ways: scale mismatches (`thousands` vs. `millions`), missed table footnotes, lookalike entity confusion, and hallucinated answers when evidence is missing. Rather than building an unmeasured chat wrapper, this lab benchmarks retrieval, abstention discipline, citation validity, latency, and token cost across a **24-case TAT-QA & adversarial trap suite**.

## Benchmark Results (`runs/eval_report_20261203_135218.json`)

| Metric | Pipeline A (Baseline) | Pipeline B (Contextual + Cited) | Trade-off / Takeaway |
| :--- | :---: | :---: | :--- |
| **Retrieval Hit Rate** | 91.7% | **95.8%** | Hybrid (0.7 dense + 0.3 lexical) + doc/scale headers improved recall |
| **Abstention Accuracy** | 87.5% | **95.8%** | Structured schema + explicit abstention rules cut trap hallucinations |
| **Citation Validity** | 8.3% | **91.7%** | Machine-verifiable `doc_id` citations enforced via Pydantic |
| **Avg Latency** | **9,588 ms** | 17,050 ms | ~1.8x slower due to structured JSON & richer context |
| **Total Tokens (24 cases)** | **30,117** | 84,808 | ~2.8x token cost for contextual prefixes + citations |

### Documented Failure Modes
* **Over-abstention on multi-step derivations (`tatqa_q_07`):** Strict abstention guardrails occasionally refuse valid arithmetic derivations even when source rows are retrieved.
* **Top-3 retrieval miss (`tatqa_q_12`):** Relevant document ranked outside `top_k=3`, causing Pipeline B to miss the ground-truth source.

## Architecture & UI Tabs (`ui_app.py`)
1. **Head-to-Head Scorecard:** Executive KPI deltas and cost/latency trade-off table loaded directly from saved evaluation reports.
2. **Case & Failure Inspector:** Filter all 24 cases by slice (`grounded_lookup`, `grounded_derivation`, `scale_trap`, `table_footnote_trap`, `citation_lookalike_trap`, `unanswerable_abstention_trap`) or isolate Pipeline B misses.
3. **Corpus Explorer:** Inspect the 16 Markdown financial documents (scale headers, narratives, footnotes, tables).
4. **Financial Diligence Agent (`Small Doc` Sandbox):** 4-step bounded tool-using agent (`search_corpus`, `read_document`, `calculate`, `final_answer`) with visible execution trace and optional small snippet/file testing.

## Quickstart
```bash
git clone [https://github.com/](https://github.com/)<YOUR_USERNAME>/tatqa-rag-lab.git
cd tatqa-rag-lab
python -m venv .venv
# Windows: .venv\Scripts\activate | macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # Add your OPENROUTER_API_KEY
streamlit run ui_app.py

## Key Results (Latest Run: `eval_report_20261203_135218.json`)
- **Retrieval Hit Rate (top-3):** Pipeline A `91.7%` (22/24) vs. Pipeline B `95.8%` (23/24)
- **Abstention Accuracy:** Pipeline A `87.5%` (21/24) vs. Pipeline B `95.8%` (23/24)
- **Citation Validity:** Pipeline A `8.3%` (2/24, no structured citations) vs. Pipeline B `91.7%` (22/24)
- **Numeric Answer Match (17 numeric cases):** Pipeline A `76.5%` (13/17) vs. Pipeline B `82.4%` (14/17)
- **Cost & Latency Trade-off:** Pipeline B averaged `17,050 ms` and `84,808` total tokens vs. Pipeline A at `9,588 ms` and `30,117` tokens.

## Real Failure Modes & Engineering Trade-offs Observed
1. **Over-Abstention (`tatqa_q_07`):** Strict abstention instructions prevented hallucinations on unanswerable traps (`100%` pass on traps) but caused Pipeline B to abstain even after retrieving the relevant document (`hit=True`) for a multi-step derivation.
2. **Retrieval Recall Gap (`tatqa_q_12`):** Top-3 retrieval missed `tatqa_12_uid_12` in both pipelines, leading Pipeline B to answer from other retrieved documents rather than abstaining (`cit=False`).
3. **Scale & Unit Formatting (`tatqa_q_06`):** Converting `$1,791,790 thousand` to `$1.7918 billion` / `$1,791.8 million` is financially reasonable prose, but creates unit-mismatch risk if downstream consumers expect exact raw table units.

