from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import settings
from src.pipeline_a_baseline import BaselineRAGPipeline
from src.pipeline_b_contextual import ContextualCitedRAGPipeline


@dataclass
class CaseEvalRecord:
    case_id: str
    slice_type: str
    should_abstain: bool
    required_sources: list[str]
    pipeline_a: dict[str, Any]
    pipeline_b: dict[str, Any]


def looks_like_abstention(text: str) -> bool:
    lower = text.lower()
    patterns = [
        r"\bnot (?:mentioned|disclosed|present|provided|available|found)\b",
        r"\bcannot (?:answer|determine|find)\b",
        r"\bno (?:information|mention|data|evidence)\b",
        r"\babstain\b",
    ]
    return any(re.search(pat, lower) for pat in patterns)


def score_pipeline_a(case: dict[str, Any], out: Any) -> dict[str, Any]:
    should_abstain = bool(case["should_abstain"])
    required = list(case["required_sources"])
    retrieved = list(out.retrieved_doc_ids)

    recall_hit = True if should_abstain else any(doc in retrieved for doc in required)
    abstain_correct = (
        looks_like_abstention(out.answer) if should_abstain else not looks_like_abstention(out.answer)
    )
    citation_valid = True if should_abstain else False

    return {
        "abstained_inferred": looks_like_abstention(out.answer),
        "abstain_correct": abstain_correct,
        "retrieval_hit": recall_hit,
        "citation_valid": citation_valid,
        "retrieved_doc_ids": retrieved,
        "citations": [],
        "answer": out.answer,
        "latency_ms": out.latency_ms,
        "prompt_tokens": out.prompt_tokens,
        "completion_tokens": out.completion_tokens,
    }


def score_pipeline_b(case: dict[str, Any], out: Any) -> dict[str, Any]:
    should_abstain = bool(case["should_abstain"])
    required = list(case["required_sources"])
    retrieved = list(out.retrieved_doc_ids)
    citations = list(out.citations)

    recall_hit = True if should_abstain else any(doc in retrieved for doc in required)
    abstain_correct = out.abstained == should_abstain

    if should_abstain:
        citation_valid = (len(citations) == 0) and out.abstained
    else:
        citation_valid = (not out.abstained) and any(doc in citations for doc in required)

    return {
        "abstained": out.abstained,
        "abstain_correct": abstain_correct,
        "retrieval_hit": recall_hit,
        "citation_valid": citation_valid,
        "retrieved_doc_ids": retrieved,
        "citations": citations,
        "evidence_quote": out.evidence_quote,
        "answer": out.answer,
        "latency_ms": out.latency_ms,
        "prompt_tokens": out.prompt_tokens,
        "completion_tokens": out.completion_tokens,
    }


def summarize_metrics(records: list[CaseEvalRecord], side: str) -> dict[str, Any]:
    total = len(records)
    if total == 0:
        return {}
    items = [getattr(r, side) for r in records]
    return {
        "total_cases": total,
        "retrieval_hit_rate": round(sum(1 for x in items if x["retrieval_hit"]) / total, 3),
        "abstain_accuracy": round(sum(1 for x in items if x["abstain_correct"]) / total, 3),
        "citation_accuracy": round(sum(1 for x in items if x["citation_valid"]) / total, 3),
        "avg_latency_ms": round(sum(x["latency_ms"] for x in items) / total, 1),
        "total_prompt_tokens": sum(x["prompt_tokens"] for x in items),
        "total_completion_tokens": sum(x["completion_tokens"] for x in items),
    }


def summarize_by_slice(records: list[CaseEvalRecord]) -> dict[str, Any]:
    slices = sorted({r.slice_type for r in records})
    out: dict[str, Any] = {}
    for sl in slices:
        sub = [r for r in records if r.slice_type == sl]
        out[sl] = {
            "count": len(sub),
            "pipeline_a": summarize_metrics(sub, "pipeline_a"),
            "pipeline_b": summarize_metrics(sub, "pipeline_b"),
        }
    return out


def save_report(path: Path, records: list[CaseEvalRecord]) -> dict[str, Any]:
    summary_a = summarize_metrics(records, "pipeline_a")
    summary_b = summarize_metrics(records, "pipeline_b")
    report_obj = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "chat_model": settings.chat_model,
        "embed_model": settings.embed_model,
        "completed_cases": len(records),
        "summary": {
            "pipeline_a": summary_a,
            "pipeline_b": summary_b,
        },
        "by_slice": summarize_by_slice(records),
        "records": [asdict(r) for r in records],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report_obj, indent=2, ensure_ascii=False), encoding="utf-8")
    return report_obj


def main() -> None:
    payload = json.loads(settings.eval_cases_path.read_text(encoding="utf-8"))
    cases: list[dict[str, Any]] = payload["cases"]

    checkpoint_path = settings.runs_dir / "latest_eval_checkpoint.json"
    completed_map: dict[str, CaseEvalRecord] = {}
    if checkpoint_path.exists():
        prev = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        for r in prev.get("records", []):
            completed_map[r["case_id"]] = CaseEvalRecord(**r)
        if completed_map:
            print(f"Resuming from checkpoint: {len(completed_map)}/{len(cases)} cases already saved.")

    pipe_a = BaselineRAGPipeline(top_k=3)
    pipe_b = ContextualCitedRAGPipeline(top_k=3)

    chunks_a = pipe_a.build_index()
    chunks_b = pipe_b.build_index()
    print(f"Built indexes -> Pipeline A: {chunks_a} naive chunks | Pipeline B: {chunks_b} contextual chunks\n")

    ordered_records: list[CaseEvalRecord] = []
    for idx, case in enumerate(cases, start=1):
        cid = case["case_id"]
        if cid in completed_map:
            rec = completed_map[cid]
            ordered_records.append(rec)
            print(f"[{idx:02d}/{len(cases)}] {cid} (cached)")
            continue

        out_a = pipe_a.run_case(case)
        out_b = pipe_b.run_case(case)
        rec = CaseEvalRecord(
            case_id=cid,
            slice_type=case["slice_type"],
            should_abstain=bool(case["should_abstain"]),
            required_sources=list(case["required_sources"]),
            pipeline_a=score_pipeline_a(case, out_a),
            pipeline_b=score_pipeline_b(case, out_b),
        )
        ordered_records.append(rec)
        save_report(checkpoint_path, ordered_records)

        print(
            f"[{idx:02d}/{len(cases)}] {cid} ({case['slice_type']}) "
            f"| A: hit={rec.pipeline_a['retrieval_hit']} abs={rec.pipeline_a['abstain_correct']} cit={rec.pipeline_a['citation_valid']} "
            f"| B: hit={rec.pipeline_b['retrieval_hit']} abs={rec.pipeline_b['abstain_correct']} cit={rec.pipeline_b['citation_valid']}"
        )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    final_path = settings.runs_dir / f"eval_report_{stamp}.json"
    report = save_report(final_path, ordered_records)

    print("\n=== HEAD-TO-HEAD SUMMARY (PIPELINE A vs PIPELINE B) ===")
    print("Pipeline A (Baseline):", report["summary"]["pipeline_a"])
    print("Pipeline B (Contextual+Cited):", report["summary"]["pipeline_b"])
    print(f"\nSaved full evaluation report to: {final_path}")


if __name__ == "__main__":
    main()