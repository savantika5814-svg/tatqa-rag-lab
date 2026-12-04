from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st

from src.config import settings
from src.diligence_agent import FinancialDiligenceAgent


st.set_page_config(
    page_title="TAT-QA Financial RAG Benchmark Lab",
    page_icon="📊",
    layout="wide",
)


def load_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def list_reports(runs_dir: Path) -> list[Path]:
    if not runs_dir.exists():
        return []
    return sorted(runs_dir.glob("eval_report_*.json"), reverse=True)


def load_corpus_docs(corpus_dir: Path) -> dict[str, str]:
    if not corpus_dir.exists():
        return {}
    return {p.stem: p.read_text(encoding="utf-8") for p in sorted(corpus_dir.glob("*.md"))}


def main() -> None:
    st.title("TAT-QA Financial RAG Benchmark Lab")
    st.caption(
        "Comparing Naive Baseline RAG (Pipeline A) vs. Structure-Aware Contextual Chunking + "
        "Hybrid Retrieval + Pydantic Citations & Abstention (Pipeline B) + Tool-Using Diligence Agent"
    )

    eval_payload = load_json_safe(settings.eval_cases_path)
    cases: list[dict[str, Any]] = eval_payload["cases"] if eval_payload else []
    cases_by_id = {c["case_id"]: c for c in cases}

    reports = list_reports(settings.runs_dir)
    corpus_docs = load_corpus_docs(settings.corpus_dir)

    if not reports:
        st.warning("No `eval_report_*.json` found in `runs/`. Run `python -m scripts.run_eval` first.")
        return

    with st.sidebar:
        st.header("Evaluation Source")
        selected_report_path = st.selectbox(
            "Evaluation Report",
            options=reports,
            format_func=lambda p: p.name,
        )
        st.caption("Case-specific filters live inside **Tab 2: Case & Failure Inspector**.")

    report = load_json_safe(selected_report_path) or {}
    summary = report.get("summary", {})
    sum_a = summary.get("pipeline_a", {})
    sum_b = summary.get("pipeline_b", {})
    records: list[dict[str, Any]] = report.get("records", [])

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Head-to-Head Scorecard",
            "2. Case & Failure Inspector",
            "3. Corpus Explorer",
            "4. Financial Diligence Agent",
        ]
    )

    # --- TAB 1: SCORECARD ---
    with tab1:
        st.subheader("Pipeline A (Baseline) vs. Pipeline B (Contextual + Cited)")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "Retrieval Hit Rate",
            f"{sum_b.get('retrieval_hit_rate', 0)*100:.1f}%",
            f"{(sum_b.get('retrieval_hit_rate', 0) - sum_a.get('retrieval_hit_rate', 0))*100:+.1f}% vs A",
        )
        c2.metric(
            "Abstention Accuracy",
            f"{sum_b.get('abstain_accuracy', 0)*100:.1f}%",
            f"{(sum_b.get('abstain_accuracy', 0) - sum_a.get('abstain_accuracy', 0))*100:+.1f}% vs A",
        )
        c3.metric(
            "Citation Validity",
            f"{sum_b.get('citation_accuracy', 0)*100:.1f}%",
            f"{(sum_b.get('citation_accuracy', 0) - sum_a.get('citation_accuracy', 0))*100:+.1f}% vs A",
        )
        c4.metric(
            "Avg Latency (Pipeline B)",
            f"{sum_b.get('avg_latency_ms', 0):.0f} ms",
            f"{sum_b.get('avg_latency_ms', 0) - sum_a.get('avg_latency_ms', 0):+.0f} ms vs A",
            delta_color="inverse",
        )

        st.markdown("### Cost, Latency & Architecture Trade-off")
        st.table(
            [
                {
                    "Pipeline": "Pipeline A (Baseline)",
                    "Chunking & Retrieval": "500-char fixed chunks + Dense cosine (top-3)",
                    "Hit Rate": f"{sum_a.get('retrieval_hit_rate', 0)*100:.1f}%",
                    "Abstain Acc.": f"{sum_a.get('abstain_accuracy', 0)*100:.1f}%",
                    "Citation Acc.": f"{sum_a.get('citation_accuracy', 0)*100:.1f}%",
                    "Avg Latency": f"{sum_a.get('avg_latency_ms', 0):.1f} ms",
                    "Total Tokens": sum_a.get("total_prompt_tokens", 0) + sum_a.get("total_completion_tokens", 0),
                },
                {
                    "Pipeline": "Pipeline B (Contextual + Cited)",
                    "Chunking & Retrieval": "Doc/Scale-prefixed chunks + Hybrid (0.7 dense + 0.3 lexical) + Pydantic JSON",
                    "Hit Rate": f"{sum_b.get('retrieval_hit_rate', 0)*100:.1f}%",
                    "Abstain Acc.": f"{sum_b.get('abstain_accuracy', 0)*100:.1f}%",
                    "Citation Acc.": f"{sum_b.get('citation_accuracy', 0)*100:.1f}%",
                    "Avg Latency": f"{sum_b.get('avg_latency_ms', 0):.1f} ms",
                    "Total Tokens": sum_b.get("total_prompt_tokens", 0) + sum_b.get("total_completion_tokens", 0),
                },
            ]
        )

        st.info(
            "**Key Engineering Takeaways:** Pipeline B improves retrieval recall, trap abstention, and machine-checkable "
            "citations, while trading off higher token usage and latency. Known failure modes include over-abstention "
            "on multi-step derivations (`tatqa_q_07`) and top-3 retrieval recall misses (`tatqa_q_12`)."
        )

    # --- TAB 2: CASE & FAILURE INSPECTOR (WITH OWN FILTERS) ---
    with tab2:
        st.subheader("Case & Failure Inspector")
        slice_options = ["all"] + sorted({c["slice_type"] for c in cases})

        f_col1, f_col2 = st.columns([1.2, 1.8])
        with f_col1:
            selected_slice = st.selectbox("Filter by Slice Type", options=slice_options, key="tab2_slice")
        with f_col2:
            st.write("")
            st.write("")
            only_b_issues = st.checkbox(
                "Show only cases where Pipeline B missed a check",
                value=False,
                key="tab2_only_b_issues",
            )

        filtered: list[dict[str, Any]] = []
        for rec in records:
            if selected_slice != "all" and rec.get("slice_type") != selected_slice:
                continue
            pb = rec.get("pipeline_b", {})
            b_ok = bool(pb.get("retrieval_hit")) and bool(pb.get("abstain_correct")) and bool(pb.get("citation_valid"))
            if only_b_issues and b_ok:
                continue
            filtered.append(rec)

        st.write(f"Showing **{len(filtered)}** of **{len(records)}** evaluation cases.")
        for rec in filtered:
            cid = rec["case_id"]
            meta = cases_by_id.get(cid, {})
            pa = rec.get("pipeline_a", {})
            pb = rec.get("pipeline_b", {})
            b_ok = bool(pb.get("retrieval_hit")) and bool(pb.get("abstain_correct")) and bool(pb.get("citation_valid"))
            badge = "✅" if b_ok else "⚠️"

            with st.expander(f"{badge} {cid} — `{rec.get('slice_type')}`"):
                st.markdown(f"**Question:** {meta.get('question', '(question metadata unavailable)')}")
                st.markdown(
                    f"**Expected Answer:** `{meta.get('expected_answer')}` | "
                    f"**Should Abstain:** `{rec.get('should_abstain')}` | "
                    f"**Required Sources:** `{rec.get('required_sources')}`"
                )
                left, right = st.columns(2)
                with left:
                    st.markdown("#### Pipeline A (Baseline)")
                    st.caption(
                        f"hit={pa.get('retrieval_hit')} | abs_ok={pa.get('abstain_correct')} | "
                        f"cit_ok={pa.get('citation_valid')} | {pa.get('latency_ms')} ms"
                    )
                    st.caption(f"Retrieved: `{pa.get('retrieved_doc_ids')}`")
                    st.write(pa.get("answer", ""))
                with right:
                    st.markdown("#### Pipeline B (Contextual + Cited)")
                    st.caption(
                        f"hit={pb.get('retrieval_hit')} | abs_ok={pb.get('abstain_correct')} | "
                        f"cit_ok={pb.get('citation_valid')} | abstained={pb.get('abstained')} | {pb.get('latency_ms')} ms"
                    )
                    st.caption(f"Retrieved: `{pb.get('retrieved_doc_ids')}` | Citations: `{pb.get('citations')}`")
                    st.write(pb.get("answer", ""))
                    if pb.get("evidence_quote"):
                        st.markdown(f"> *Evidence:* {pb.get('evidence_quote')}")

    # --- TAB 3: CORPUS EXPLORER ---
    with tab3:
        if not corpus_docs:
            st.warning("No Markdown files found in `data/corpus/`.")
        else:
            doc_name = st.selectbox("Select TAT-QA Corpus Document", options=list(corpus_docs.keys()))
            st.markdown(corpus_docs[doc_name])

    # --- TAB 4: FINANCIAL DILIGENCE AGENT + SMALL DOC SANDBOX ---
    with tab4:
        st.subheader("Financial Diligence Agent (`Small Doc` Sandbox + 16 TAT-QA Docs)")
        st.info(
            "**`Small Doc` Scope Notice:** Designed for **small documents or short snippets** (up to ~12,000 characters, "
            "such as a brief table, footnote, or memo) alongside the 16 TAT-QA files. **Large datasets** (big PDFs, "
            "multi-sheet workbooks, or large corpora) are **not apt** here due to context limits, token cost, and API rate limits."
        )

        agent_case_ids = [c["case_id"] for c in cases]
        preset_id = st.selectbox(
            "Sample Question Preset",
            options=["(Write Custom Question)"] + agent_case_ids,
            key="agent_preset_select",
        )
        preset_q = (
            cases_by_id[preset_id]["question"]
            if preset_id != "(Write Custom Question)" and preset_id in cases_by_id
            else "What was the average operating income from 2015 to 2019 including its scale?"
        )
        agent_q = st.text_area("Ask the Agent a Question", value=preset_q, height=80, key="agent_question_box")

        st.markdown("#### Optional `Small Doc` Input (User-Supplied Snippet or File)")
        uploaded_small = st.file_uploader(
            "Upload a `Small Doc` (.md, .txt, .csv)",
            type=["md", "txt", "csv"],
            help="Best for small financial tables/notes (<12,000 chars). Large datasets are not apt.",
        )
        pasted_small = st.text_area(
            "Or paste a `Small Doc` text/table snippet here",
            value="",
            height=110,
            placeholder="Example: Revenue ($M): 2023 = 120, 2024 = 150. Footnote: excludes discontinued unit.",
        )

        small_doc_content = ""
        small_doc_label = "small_doc_01"
        if uploaded_small is not None:
            raw_bytes = uploaded_small.getvalue()
            small_doc_content = raw_bytes.decode("utf-8", errors="replace")
            small_doc_label = Path(uploaded_small.name).stem
        elif pasted_small.strip():
            small_doc_content = pasted_small.strip()

        if small_doc_content:
            char_len = len(small_doc_content)
            st.caption(f"`Small Doc` loaded: `{small_doc_label}` ({char_len:,} characters)")
            if char_len > 12_000:
                st.warning(
                    "This input is larger than recommended for a `Small Doc` here (>12,000 chars). "
                    "Large datasets are not apt for this lightweight sandbox and may hit token or rate limits."
                )

        if st.button("Run Diligence Agent (`Small Doc` Mode)"):
            extra_map = {small_doc_label: small_doc_content} if small_doc_content.strip() else None
            try:
                with st.spinner("Agent searching, reading documents, and checking calculations..."):
                    agent = FinancialDiligenceAgent(max_steps=4, extra_docs=extra_map)
                    agent.prepare()
                    result = agent.run(agent_q)

                ans_col, info_col = st.columns([1.15, 1.0])
                with ans_col:
                    st.markdown("### Final Agent Output")
                    st.caption(
                        f"Mode: `Small Doc` | Abstained: `{result.abstained}` | "
                        f"Citations: `{result.citations}` | Latency: `{result.total_latency_ms} ms` | "
                        f"Tokens: `{result.total_tokens}`"
                    )
                    st.write(result.answer)

                with info_col:
                    st.markdown("### Agent Trace & Info (Steps Taken)")
                    if not result.steps:
                        st.write("No intermediate tool steps recorded.")
                    for ev in result.steps:
                        st.markdown(f"**Step {ev.step} — `{ev.action}`** (`{ev.detail}`)")
                        st.caption(ev.observation_preview)
            except Exception as exc:
                st.error(f"Agent run failed (often OpenRouter rate limit 429 or missing key): {exc}")


if __name__ == "__main__":
    main()