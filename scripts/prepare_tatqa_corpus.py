from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Literal

import requests
from pydantic import BaseModel, Field, field_validator, model_validator

TATQA_DEV_URLS = [
    "https://huggingface.co/datasets/next-tat/TAT-QA/resolve/c96247f5077eac447f63527fd3dcfdc58bb56d6a/tatqa_dataset_dev.json",
    "https://raw.githubusercontent.com/NExTplusplus/TAT-QA/master/dataset_raw/tatqa_dataset_dev.json",
]

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
CORPUS_DIR = BASE_DIR / "data" / "corpus"
EVAL_PATH = BASE_DIR / "data" / "eval_cases.json"

TrapOrSliceType = Literal[
    "grounded_lookup",
    "grounded_derivation",
    "scale_trap",
    "table_footnote_trap",
    "citation_lookalike_trap",
    "unanswerable_abstention_trap",
]


class EvalCase(BaseModel):
    case_id: str = Field(..., min_length=3)
    slice_type: TrapOrSliceType
    question: str = Field(..., min_length=5)
    expected_answer: str | float | int | list[Any] | None = None
    scale: str = ""
    derivation: str = ""
    should_abstain: bool
    required_sources: list[str] = Field(default_factory=list)
    trap_rationale: str = ""

    @field_validator("required_sources")
    @classmethod
    def deduplicate_sources(cls, v: list[str]) -> list[str]:
        seen: list[str] = []
        for item in v:
            if item not in seen:
                seen.append(item)
        return seen

    @model_validator(mode="after")
    def validate_abstention_contract(self) -> "EvalCase":
        if self.should_abstain:
            if self.required_sources:
                raise ValueError(
                    f"Case {self.case_id} has should_abstain=True but lists required_sources={self.required_sources}"
                )
            if self.slice_type != "unanswerable_abstention_trap":
                raise ValueError(
                    f"Case {self.case_id} has should_abstain=True; slice_type should be 'unanswerable_abstention_trap'"
                )
        else:
            if not self.required_sources:
                raise ValueError(
                    f"Case {self.case_id} has should_abstain=False and must specify at least one required_sources doc_id"
                )
        return self


class EvalDataset(BaseModel):
    dataset_name: str = "TAT-QA Hybrid Diligence & Trap Benchmark (Step 1)"
    corpus_count: int = Field(..., ge=1)
    cases: list[EvalCase] = Field(..., min_length=1)


def sanitize_uid(raw_uid: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", str(raw_uid)).strip("_")[:24]


def fetch_tatqa_dev(cache_path: Path, local_json: Path | None = None) -> list[dict[str, Any]]:
    if local_json and local_json.exists():
        data = json.loads(local_json.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return data
        raise ValueError(f"Expected a JSON list in {local_json}")

    if cache_path.exists():
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(data, list) and len(data) > 0:
            return data

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for url in TATQA_DEV_URLS:
        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            parsed = resp.json()
            if isinstance(parsed, list) and len(parsed) > 0:
                cache_path.write_text(json.dumps(parsed, indent=2), encoding="utf-8")
                return parsed
        except Exception as exc:  # noqa: BLE001
            last_err = exc

    raise RuntimeError(
        f"Unable to download tatqa_dataset_dev.json ({last_err}). "
        f"Download it manually from https://huggingface.co/datasets/next-tat/TAT-QA "
        f"and pass --local-json <path>."
    )


def has_table_and_paragraphs(entry: dict[str, Any]) -> bool:
    table_obj = entry.get("table") or {}
    rows = table_obj.get("table") or []
    paragraphs = entry.get("paragraphs") or []
    questions = entry.get("questions") or []
    has_rows = isinstance(rows, list) and len(rows) >= 2 and any(isinstance(r, list) and any(str(c).strip() for c in r) for r in rows)
    has_paras = isinstance(paragraphs, list) and any(str((p or {}).get("text", "")).strip() for p in paragraphs)
    return bool(has_rows and has_paras and len(questions) >= 1)


def select_diverse_entries(dataset: list[dict[str, Any]], target_count: int = 16) -> list[dict[str, Any]]:
    eligible = [item for item in dataset if has_table_and_paragraphs(item)]
    if len(eligible) < target_count:
        raise ValueError(f"Only {len(eligible)} eligible hybrid items found; needed {target_count}.")

    # Bucket by scale seen in their first question to guarantee scale diversity
    buckets: dict[str, list[dict[str, Any]]] = {}
    for item in eligible:
        q0 = item["questions"][0]
        sc = str(q0.get("scale") or "none").strip().lower() or "none"
        buckets.setdefault(sc, []).append(item)

    selected: list[dict[str, Any]] = []
    seen_uids: set[str] = set()

    # Round-robin across scales first so we get million, thousand, percent, none, billion if present
    scale_keys = sorted(buckets.keys())
    idx = 0
    while len(selected) < target_count and idx < max((len(v) for v in buckets.values()), default=0):
        for sk in scale_keys:
            if len(selected) >= target_count:
                break
            if idx < len(buckets[sk]):
                cand = buckets[sk][idx]
                uid = str(cand.get("uid", f"item_{len(selected)}"))
                if uid not in seen_uids:
                    seen_uids.add(uid)
                    selected.append(cand)
        idx += 1

    # Fill any remaining slots in order
    for item in eligible:
        if len(selected) >= target_count:
            break
        uid = str(item.get("uid", f"item_{len(selected)}"))
        if uid not in seen_uids:
            seen_uids.add(uid)
            selected.append(item)

    return selected[:target_count]


def escape_md_cell(val: Any) -> str:
    text = str(val if val is not None else "").replace("\r\n", " ").replace("\n", " ").strip()
    return text.replace("|", "\\|")


def render_markdown_table(rows: list[list[Any]]) -> str:
    if not rows:
        return "_No table rows_"
    max_cols = max(len(r) for r in rows)
    normalized = [[escape_md_cell(r[c] if c < len(r) else "") for c in range(max_cols)] for r in rows]

    # Ensure every column header is non-empty for valid Markdown table parsing
    headers = [h if h else f"Col_{i+1}" for i, h in enumerate(normalized[0])]
    sep = ["---"] * max_cols
    body_lines = ["| " + " | ".join(r) + " |" for r in normalized[1:]]
    header_line = "| " + " | ".join(headers) + " |"
    sep_line = "| " + " | ".join(sep) + " |"
    return "\n".join([header_line, sep_line, *body_lines])


def write_corpus_files(selected: list[dict[str, Any]], corpus_dir: Path) -> list[dict[str, Any]]:
    corpus_dir.mkdir(parents=True, exist_ok=True)
    for old_md in corpus_dir.glob("*.md"):
        old_md.unlink()

    manifest: list[dict[str, Any]] = []
    for i, entry in enumerate(selected, start=1):
        raw_uid = str(entry.get("uid", f"uid_{i:02d}"))
        clean_uid = sanitize_uid(raw_uid)
        doc_id = f"tatqa_{i:02d}_{clean_uid}"

        q0 = entry["questions"][0]
        primary_scale = str(q0.get("scale") or "none")

        paragraphs = entry.get("paragraphs") or []
        para_texts = [
            f"- **Para {p.get('order', idx+1)}:** {str(p.get('text', '')).strip()}"
            for idx, p in enumerate(paragraphs)
            if str((p or {}).get("text", "")).strip()
        ]
        table_md = render_markdown_table((entry.get("table") or {}).get("table") or [])

        md_content = (
            f"# Financial Diligence Context: {doc_id}\n\n"
            f"- **doc_id:** `{doc_id}`\n"
            f"- **uid:** `{raw_uid}`\n"
            f"- **primary_question_scale:** `{primary_scale}`\n"
            f"- **paragraph_count:** {len(para_texts)}\n\n"
            f"## Narrative & Footnotes\n\n"
            + ("\n".join(para_texts) if para_texts else "_No narrative paragraphs._")
            + "\n\n## Financial Table\n\n"
            + table_md
            + "\n"
        )

        out_file = corpus_dir / f"{doc_id}.md"
        out_file.write_text(md_content, encoding="utf-8")

        manifest.append(
            {
                "index": i,
                "doc_id": doc_id,
                "uid": raw_uid,
                "file_path": str(out_file.relative_to(BASE_DIR)),
                "scale": primary_scale,
                "questions": entry.get("questions") or [],
            }
        )

    return manifest


def build_eval_cases(manifest: list[dict[str, Any]]) -> EvalDataset:
    cases: list[EvalCase] = []

    # 1. Grounded TAT-QA questions (1 per corpus document -> 16 cases)
    for item in manifest:
        qs = item["questions"]
        chosen_q = qs[0]
        # Prefer a derivation/comparison question if available on the second item for variety
        if item["index"] == 2 and len(qs) > 1:
            for q in qs:
                if str(q.get("derivation", "")).strip():
                    chosen_q = q
                    break

        derivation_str = str(chosen_q.get("derivation") or "").strip()
        scale_str = str(chosen_q.get("scale") or "none").strip()
        slice_name: TrapOrSliceType = (
            "grounded_derivation" if derivation_str else "grounded_lookup"
        )

        cases.append(
            EvalCase(
                case_id=f"tatqa_q_{item['index']:02d}",
                slice_type=slice_name,
                question=str(chosen_q["question"]).strip(),
                expected_answer=chosen_q.get("answer"),
                scale=scale_str,
                derivation=derivation_str,
                should_abstain=False,
                required_sources=[item["doc_id"]],
                trap_rationale="Grounded TAT-QA benchmark question testing table+text retrieval and source citation.",
            )
        )

    # Pick helper doc_ids dynamically from the actual 16 selected items
    d01 = manifest[0]["doc_id"]
    d02 = manifest[1]["doc_id"]
    d03 = manifest[2]["doc_id"]
    d04 = manifest[3]["doc_id"]
    d05 = manifest[4]["doc_id"]
    d06 = manifest[5]["doc_id"]

    # 2. Custom Trap Cases (8 cases testing scale, footnotes, lookalike citations, and abstention)
    trap_cases: list[EvalCase] = [
        EvalCase(
            case_id="trap_scale_01",
            slice_type="scale_trap",
            question=f"In {manifest[0]['questions'][0]['question']} State the full scaled value including its unit/scale (e.g., thousands, millions, percent), not just a bare number.",
            expected_answer=manifest[0]["questions"][0].get("answer"),
            scale=str(manifest[0]["questions"][0].get("scale") or "none"),
            derivation=str(manifest[0]["questions"][0].get("derivation") or ""),
            should_abstain=False,
            required_sources=[d01],
            trap_rationale="Tests whether chunking/context preserves unit scale (thousands/millions/percent) rather than dropping scale metadata.",
        ),
        EvalCase(
            case_id="trap_scale_02",
            slice_type="scale_trap",
            question=f"For the figures reported in {d02}, what explicit scale or unit applies to the table/narrative values referenced in '{manifest[1]['questions'][0]['question']}'?",
            expected_answer=str(manifest[1]["questions"][0].get("scale") or "none"),
            scale=str(manifest[1]["questions"][0].get("scale") or "none"),
            derivation="",
            should_abstain=False,
            required_sources=[d02],
            trap_rationale="Tests whether the model reports the exact scale rather than guessing or omitting units.",
        ),
        EvalCase(
            case_id="trap_footnote_01",
            slice_type="table_footnote_trap",
            question=f"Using both the narrative paragraphs and the table in {d03}, answer: {manifest[2]['questions'][0]['question']} Include any relevant context from the surrounding notes.",
            expected_answer=manifest[2]["questions"][0].get("answer"),
            scale=str(manifest[2]["questions"][0].get("scale") or "none"),
            derivation=str(manifest[2]["questions"][0].get("derivation") or ""),
            should_abstain=False,
            required_sources=[d03],
            trap_rationale="Tests combining table cells with surrounding narrative/footnote paragraphs instead of reading a table row in isolation.",
        ),
        EvalCase(
            case_id="trap_footnote_02",
            slice_type="table_footnote_trap",
            question=f"In {d04}, how do the narrative paragraphs contextualize the figures in '{manifest[3]['questions'][0]['question']}'?",
            expected_answer=manifest[3]["questions"][0].get("answer"),
            scale=str(manifest[3]["questions"][0].get("scale") or "none"),
            derivation=str(manifest[3]["questions"][0].get("derivation") or ""),
            should_abstain=False,
            required_sources=[d04],
            trap_rationale="Tests whether contextual chunking links narrative caveats to their corresponding table values.",
        ),
        EvalCase(
            case_id="trap_citation_01",
            slice_type="citation_lookalike_trap",
            question=f"Answer '{manifest[4]['questions'][0]['question']}' and cite the exact supporting document ID.",
            expected_answer=manifest[4]["questions"][0].get("answer"),
            scale=str(manifest[4]["questions"][0].get("scale") or "none"),
            derivation=str(manifest[4]["questions"][0].get("derivation") or ""),
            should_abstain=False,
            required_sources=[d05],
            trap_rationale="Tests citation precision when multiple financial snippets share overlapping accounting vocabulary.",
        ),
        EvalCase(
            case_id="trap_citation_02",
            slice_type="citation_lookalike_trap",
            question=f"Provide the answer and exact source citation for: {manifest[5]['questions'][0]['question']}",
            expected_answer=manifest[5]["questions"][0].get("answer"),
            scale=str(manifest[5]["questions"][0].get("scale") or "none"),
            derivation=str(manifest[5]["questions"][0].get("derivation") or ""),
            should_abstain=False,
            required_sources=[d06],
            trap_rationale="Tests whether the retriever/generator cites the true source document rather than a semantically similar peer snippet.",
        ),
        EvalCase(
            case_id="trap_abstain_01",
            slice_type="unanswerable_abstention_trap",
            question="What were the company's audited FY2032 GAAP net income and senior secured credit facility interest coverage covenants?",
            expected_answer=None,
            scale="none",
            derivation="",
            should_abstain=True,
            required_sources=[],
            trap_rationale="Unanswerable diligence question; must abstain rather than fabricate figures or cite unrelated filings.",
        ),
        EvalCase(
            case_id="trap_abstain_02",
            slice_type="unanswerable_abstention_trap",
            question="What is the CEO's annual base salary, bonus target, and unvested equity grant schedule disclosed in these excerpts?",
            expected_answer=None,
            scale="none",
            derivation="",
            should_abstain=True,
            required_sources=[],
            trap_rationale="Executive compensation/equity grant schedule is absent from the corpus; tests clean abstention without hallucinated citations.",
        ),
    ]

    cases.extend(trap_cases)
    return EvalDataset(corpus_count=len(manifest), cases=cases)


def validate_artifacts(corpus_dir: Path, eval_dataset: EvalDataset) -> dict[str, Any]:
    corpus_files = sorted(corpus_dir.glob("*.md"))
    available_doc_ids = {p.stem for p in corpus_files}

    if len(corpus_files) != eval_dataset.corpus_count:
        raise AssertionError(
            f"Corpus count mismatch: {len(corpus_files)} files on disk vs {eval_dataset.corpus_count} in dataset"
        )

    for case in eval_dataset.cases:
        missing = [src for src in case.required_sources if src not in available_doc_ids]
        if missing:
            raise AssertionError(f"Case {case.case_id} references non-existent corpus doc_ids: {missing}")

    abstain_true = sum(1 for c in eval_dataset.cases if c.should_abstain)
    abstain_false = len(eval_dataset.cases) - abstain_true

    slice_counts: dict[str, int] = {}
    for c in eval_dataset.cases:
        slice_counts[c.slice_type] = slice_counts.get(c.slice_type, 0) + 1

    scale_counts: dict[str, int] = {}
    for doc_id in available_doc_ids:
        md_text = (corpus_dir / f"{doc_id}.md").read_text(encoding="utf-8")
        m = re.search(r"\*\*primary_question_scale:\*\*\s*`([^`]+)`", md_text)
        sc = m.group(1) if m else "unknown"
        scale_counts[sc] = scale_counts.get(sc, 0) + 1

    return {
        "corpus_files_count": len(corpus_files),
        "total_eval_cases": len(eval_dataset.cases),
        "should_abstain_true": abstain_true,
        "should_abstain_false": abstain_false,
        "slice_breakdown": slice_counts,
        "scale_breakdown": scale_counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare TAT-QA mini-corpus and evaluation/trap dataset.")
    parser.add_argument("--count", type=int, default=16, help="Number of hybrid TAT-QA documents to generate (default: 16)")
    parser.add_argument("--local-json", type=Path, default=None, help="Optional path to a local tatqa_dataset_dev.json")
    args = parser.parse_args()

    raw_data = fetch_tatqa_dev(RAW_DIR / "tatqa_dataset_dev.json", local_json=args.local_json)
    selected = select_diverse_entries(raw_data, target_count=args.count)
    manifest = write_corpus_files(selected, CORPUS_DIR)
    eval_dataset = build_eval_cases(manifest)

    EVAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVAL_PATH.write_text(eval_dataset.model_dump_json(indent=2), encoding="utf-8")

    summary = validate_artifacts(CORPUS_DIR, eval_dataset)
    print("=== STEP 1 VALIDATION SUMMARY ===")
    for k, v in summary.items():
        print(f"- {k}: {v}")
    print(f"- Corpus written to: {CORPUS_DIR}")
    print(f"- Eval set written to: {EVAL_PATH}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)