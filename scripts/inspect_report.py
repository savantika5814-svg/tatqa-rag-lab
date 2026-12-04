from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from src.config import settings


def parse_numeric_candidates(text: str) -> list[float]:
    """Extracts floats from text, handling commas, currency symbols, and percentages."""
    if not text:
        return []
    # Remove currency symbols and commas attached to digits
    cleaned = re.sub(r"[$€£¥₹]", " ", text)
    cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", cleaned)
    matches = re.findall(r"(?<![a-zA-Z0-9_])-?\d+(?:\.\d+)?%?", cleaned)
    vals: list[float] = []
    for m in matches:
        is_pct = m.endswith("%")
        num_str = m[:-1] if is_pct else m
        try:
            val = float(num_str)
            vals.append(val)
        except ValueError:
            continue
    return vals


def expected_to_floats(expected: Any) -> list[float]:
    if expected is None:
        return []
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        return [float(expected)]
    if isinstance(expected, list):
        out: list[float] = []
        for item in expected:
            out.extend(expected_to_floats(item))
        return out
    return parse_numeric_candidates(str(expected))


def score_numeric_match(
    expected_answer: Any,
    should_abstain: bool,
    answer_text: str,
    rel_tol: float = 0.02,
    abs_tol: float = 0.05,
) -> dict[str, Any]:
    """
    Lightweight numerical check against expected_answer.
    Returns:
      - match: bool | None (None when expected_answer is non-numeric text or abstention case)
      - reason: concise explanation
    """
    if should_abstain:
        return {"match": None, "reason": "abstention_case_not_numeric"}

    exp_nums = expected_to_floats(expected_answer)
    if not exp_nums:
        return {"match": None, "reason": "no_numeric_expected_answer"}

    found_nums = parse_numeric_candidates(answer_text)
    if not found_nums:
        return {"match": False, "reason": f"no_numbers_in_answer (expected {exp_nums[0]})"}

    target = exp_nums[0]
    best_diff = min(abs(x - target) for x in found_nums)
    tol = max(abs_tol, rel_tol * abs(target))
    matched = best_diff <= tol
    return {
        "match": matched,
        "expected_num": target,
        "closest_found": min(found_nums, key=lambda x: abs(x - target)),
        "abs_diff": round(best_diff, 4),
        "reason": "within_tolerance" if matched else f"diff={round(best_diff, 4)} > tol={round(tol, 4)}",
    }


def find_latest_report(runs_dir: Path) -> Path:
    reports = sorted(runs_dir.glob("eval_report_*.json"))
    if not reports:
        raise FileNotFoundError(f"No eval_report_*.json found in {runs_dir}")
    return reports[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Score numerical answers & inspect failures in an eval report.")
    parser.add_argument("--report", type=Path, default=None, help="Path to eval_report_*.json (defaults to latest)")
    parser.add_argument("--failures-only", action="store_true", help="Only print cases where A or B had any check fail")
    args = parser.parse_args()

    report_path = args.report or find_latest_report(settings.runs_dir)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    eval_payload = json.loads(settings.eval_cases_path.read_text(encoding="utf-8"))
    cases_by_id: dict[str, dict[str, Any]] = {c["case_id"]: c for c in eval_payload["cases"]}

    records = report["records"]
    num_hits_a: list[bool] = []
    num_hits_b: list[bool] = []

    print(f"Inspecting report: {report_path.name} ({len(records)} cases)\n")

    for r in records:
        cid = r["case_id"]
        case_meta = cases_by_id.get(cid, {})
        exp_ans = case_meta.get("expected_answer")
        should_abstain = bool(r["should_abstain"])

        pa = r["pipeline_a"]
        pb = r["pipeline_b"]

        na = score_numeric_match(exp_ans, should_abstain, pa.get("answer", ""))
        nb = score_numeric_match(exp_ans, should_abstain, pb.get("answer", ""))

        if na["match"] is not None:
            num_hits_a.append(bool(na["match"]))
        if nb["match"] is not None:
            num_hits_b.append(bool(nb["match"]))

        a_ok = pa["retrieval_hit"] and pa["abstain_correct"] and pa["citation_valid"] and (na["match"] is not False)
        b_ok = pb["retrieval_hit"] and pb["abstain_correct"] and pb["citation_valid"] and (nb["match"] is not False)

        if args.failures_only and a_ok and b_ok:
            continue

        print(f"=== {cid} [{r['slice_type']}] | abstain={should_abstain} | req={r['required_sources']} | expected={exp_ans!r} ===")
        print(
            f"  A -> hit={pa['retrieval_hit']} abs={pa['abstain_correct']} cit={pa['citation_valid']} "
            f"num={na['match']} ({na['reason']}) | ret={pa['retrieved_doc_ids']}"
        )
        print(
            f"  B -> hit={pb['retrieval_hit']} abs={pb['abstain_correct']} cit={pb['citation_valid']} "
            f"num={nb['match']} ({nb['reason']}) | ret={pb['retrieved_doc_ids']} | cit={pb.get('citations')}"
        )
        print(f"  A ans: {pa.get('answer', '').strip()[:180].replace(chr(10), ' ')}")
        print(f"  B ans: {pb.get('answer', '').strip()[:180].replace(chr(10), ' ')}\n")

    print("=== NUMERICAL ANSWER ACCURACY (NUMERIC GROUNDED/TRAP CASES ONLY) ===")
    if num_hits_a:
        print(f"- Pipeline A Numeric Match: {sum(num_hits_a)}/{len(num_hits_a)} ({round(sum(num_hits_a)/len(num_hits_a)*100, 1)}%)")
    if num_hits_b:
        print(f"- Pipeline B Numeric Match: {sum(num_hits_b)}/{len(num_hits_b)} ({round(sum(num_hits_b)/len(num_hits_b)*100, 1)}%)")


if __name__ == "__main__":
    main()