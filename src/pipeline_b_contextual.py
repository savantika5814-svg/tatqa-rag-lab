from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from src.config import settings
from src.llm_client import chat_completion, cosine_similarity, embed_texts


class StructuredRAGAnswer(BaseModel):
    abstained: bool = Field(
        ..., description="True ONLY if the retrieved context does not contain enough evidence to answer."
    )
    answer: str = Field(
        ..., description="Concise, grounded answer including explicit scale/units, or clear abstention message."
    )
    citations: list[str] = Field(
        default_factory=list,
        description="Exact doc_id strings supporting the answer (empty list if abstained=True).",
    )
    evidence_quote: str = Field(
        default="",
        description="Short verbatim snippet or table row from the cited document supporting the answer.",
    )


@dataclass
class ContextualChunk:
    chunk_id: str
    doc_id: str
    section: str
    scale: str
    raw_text: str
    contextual_text: str


@dataclass
class PipelineBResponse:
    case_id: str
    question: str
    abstained: bool
    answer: str
    citations: list[str]
    evidence_quote: str
    retrieved_doc_ids: list[str]
    retrieved_chunks: list[dict[str, Any]]
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int


def tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def parse_and_contextualize_doc(doc_id: str, md_text: str) -> list[ContextualChunk]:
    """Splits a hybrid Markdown doc into structure-aware chunks with prepended document/scale context."""
    scale_match = re.search(r"\*\*primary_question_scale:\*\*\s*`([^`]+)`", md_text)
    scale = scale_match.group(1) if scale_match else "unknown"

    parts = md_text.split("## Financial Table", maxsplit=1)
    narrative_part = parts[0].strip()
    table_part = ("## Financial Table\n\n" + parts[1].strip()) if len(parts) > 1 else ""

    # Extract first narrative line as lightweight document topic context
    para_lines = [
        line.strip()
        for line in narrative_part.splitlines()
        if line.strip().startswith("- **Para")
    ]
    topic_hint = para_lines[0][:180] if para_lines else f"Financial report excerpt {doc_id}"

    raw_sections: list[tuple[str, str]] = []
    if narrative_part:
        raw_sections.append(("Narrative & Footnotes", narrative_part))

    if table_part:
        table_lines = table_part.splitlines()
        # Keep header rows intact if a table is very long
        if len(table_lines) <= 22:
            raw_sections.append(("Financial Table", table_part))
        else:
            header_block = "\n".join(table_lines[:6])
            body_rows = table_lines[6:]
            step = 12
            for start in range(0, len(body_rows), step):
                sub_table = header_block + "\n" + "\n".join(body_rows[start : start + step])
                raw_sections.append((f"Financial Table (part {start // step + 1})", sub_table))

    chunks: list[ContextualChunk] = []
    for idx, (sec_name, sec_text) in enumerate(raw_sections):
        prefix = (
            f"[DOCUMENT: {doc_id} | SCALE: {scale} | SECTION: {sec_name} | "
            f"TOPIC: {topic_hint}]\n"
        )
        chunks.append(
            ContextualChunk(
                chunk_id=f"{doc_id}::ctx{idx:02d}",
                doc_id=doc_id,
                section=sec_name,
                scale=scale,
                raw_text=sec_text,
                contextual_text=prefix + sec_text,
            )
        )
    return chunks


def extract_json_object(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end >= start:
        cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


class ContextualCitedRAGPipeline:
    def __init__(
        self,
        corpus_dir: Path | None = None,
        top_k: int = 3,
        dense_weight: float = 0.7,
    ) -> None:
        self.corpus_dir = corpus_dir or settings.corpus_dir
        self.top_k = top_k
        self.dense_weight = dense_weight
        self.chunks: list[ContextualChunk] = []
        self.embeddings: list[list[float]] = []

    def build_index(self) -> int:
        md_files = sorted(self.corpus_dir.glob("*.md"))
        all_chunks: list[ContextualChunk] = []
        for path in md_files:
            raw_text = path.read_text(encoding="utf-8")
            all_chunks.extend(parse_and_contextualize_doc(path.stem, raw_text))
        self.chunks = all_chunks
        self.embeddings = embed_texts([c.contextual_text for c in self.chunks])
        return len(self.chunks)

    def hybrid_retrieve(self, query: str) -> list[tuple[ContextualChunk, float]]:
        q_vec = embed_texts([query])[0]
        q_tokens = tokenize(query)

        scored: list[tuple[ContextualChunk, float]] = []
        for chunk, emb in zip(self.chunks, self.embeddings):
            dense_score = cosine_similarity(q_vec, emb)
            c_tokens = tokenize(chunk.contextual_text)
            lexical_score = (
                len(q_tokens & c_tokens) / max(1, len(q_tokens)) if q_tokens else 0.0
            )
            hybrid_score = (
                self.dense_weight * dense_score + (1.0 - self.dense_weight) * lexical_score
            )
            scored.append((chunk, hybrid_score))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[: self.top_k]

    def run_case(self, case: dict[str, Any]) -> PipelineBResponse:
        question = case["question"]
        hits = self.hybrid_retrieve(question)
        allowed_doc_ids = list(dict.fromkeys(c.doc_id for c, _ in hits))

        context_block = "\n\n---\n\n".join(
            f"[Chunk {c.chunk_id} | hybrid_score={score:.3f}]\n{c.contextual_text}"
            for c, score in hits
        )

        system_prompt = (
            "You are a strict, evidence-grounded financial diligence analyst.\n"
            "Rules:\n"
            "1. Answer ONLY using facts explicitly present in the provided Context.\n"
            "2. If the Context does not contain the answer (or asks about missing years, executives, "
            "covenants, or unmentioned metrics), set abstained=true, citations=[], and explain clearly "
            "that the information is not present in the provided documents.\n"
            "3. Always preserve exact units/scale (e.g., millions, thousands, percent) from the SCALE metadata or table headers.\n"
            "4. Every citation in `citations` MUST be one of the exact DOCUMENT IDs present in Context.\n"
            "5. Respond ONLY with a valid JSON object matching keys: "
            '{"abstained": bool, "answer": str, "citations": [str], "evidence_quote": str}.'
        )

        user_prompt = (
            f"Allowed DOCUMENT IDs in Context: {allowed_doc_ids}\n\n"
            f"Context:\n{context_block}\n\n"
            f"Question: {question}"
        )

        res = chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
        )

        try:
            parsed_dict = extract_json_object(res.text)
            structured = StructuredRAGAnswer.model_validate(parsed_dict)
        except Exception:
            structured = StructuredRAGAnswer(
                abstained=False,
                answer=res.text,
                citations=[],
                evidence_quote="",
            )

        # Deterministic guardrail: strip any hallucinated doc_id not in retrieved context
        valid_citations = [
            cid for cid in dict.fromkeys(structured.citations) if cid in allowed_doc_ids
        ]
        if structured.abstained:
            valid_citations = []

        return PipelineBResponse(
            case_id=case["case_id"],
            question=question,
            abstained=structured.abstained,
            answer=structured.answer,
            citations=valid_citations,
            evidence_quote=structured.evidence_quote,
            retrieved_doc_ids=allowed_doc_ids,
            retrieved_chunks=[
                {"chunk_id": c.chunk_id, "doc_id": c.doc_id, "score": round(s, 4)}
                for c, s in hits
            ],
            latency_ms=res.latency_ms,
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
        )


def smoke_test(sample_limit: int = 3) -> None:
    payload = json.loads(settings.eval_cases_path.read_text(encoding="utf-8"))
    cases = payload["cases"]
    chosen = [cases[0], cases[16], cases[-1]][:sample_limit]

    rag = ContextualCitedRAGPipeline(top_k=3)
    n_chunks = rag.build_index()
    print(f"Indexed {n_chunks} contextual chunks across 16 documents.\n")

    for c in chosen:
        out = rag.run_case(c)
        print(f"=== {out.case_id} ({c['slice_type']}) ===")
        print(f"Q: {out.question}")
        print(
            f"Expected: {c['expected_answer']} | should_abstain={c['should_abstain']} | required={c['required_sources']}"
        )
        print(f"Retrieved docs: {out.retrieved_doc_ids}")
        print(f"Abstained: {out.abstained} | Citations: {out.citations}")
        print(f"Pipeline B Answer: {out.answer}")
        print(f"Evidence Quote: {out.evidence_quote}")
        print(f"Latency: {out.latency_ms} ms | Tokens: {out.prompt_tokens}+{out.completion_tokens}\n")


if __name__ == "__main__":
    smoke_test()