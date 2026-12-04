from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.config import settings
from src.llm_client import chat_completion, cosine_similarity, embed_texts


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str


@dataclass
class PipelineAResponse:
    case_id: str
    question: str
    answer: str
    retrieved_doc_ids: list[str]
    retrieved_chunks: list[dict[str, Any]]
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int


def naive_chunk_text(doc_id: str, text: str, chunk_size: int = 500, overlap: int = 80) -> list[Chunk]:
    """Standard fixed-window character chunking without document/table/scale headers."""
    chunks: list[Chunk] = []
    start = 0
    idx = 0
    step = max(1, chunk_size - overlap)
    while start < len(text):
        piece = text[start : start + chunk_size].strip()
        if piece:
            chunks.append(Chunk(chunk_id=f"{doc_id}::c{idx:02d}", doc_id=doc_id, text=piece))
            idx += 1
        start += step
    return chunks


class BaselineRAGPipeline:
    def __init__(self, corpus_dir: Path | None = None, top_k: int = 3) -> None:
        self.corpus_dir = corpus_dir or settings.corpus_dir
        self.top_k = top_k
        self.chunks: list[Chunk] = []
        self.embeddings: list[list[float]] = []

    def build_index(self) -> int:
        md_files = sorted(self.corpus_dir.glob("*.md"))
        all_chunks: list[Chunk] = []
        for path in md_files:
            raw_text = path.read_text(encoding="utf-8")
            all_chunks.extend(naive_chunk_text(path.stem, raw_text))
        self.chunks = all_chunks
        self.embeddings = embed_texts([c.text for c in self.chunks])
        return len(self.chunks)

    def retrieve(self, query: str) -> list[tuple[Chunk, float]]:
        q_vec = embed_texts([query])[0]
        scored = [
            (chunk, cosine_similarity(q_vec, emb))
            for chunk, emb in zip(self.chunks, self.embeddings)
        ]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[: self.top_k]

    def run_case(self, case: dict[str, Any]) -> PipelineAResponse:
        question = case["question"]
        hits = self.retrieve(question)
        context_block = "\n\n---\n\n".join(
            f"[Chunk {c.chunk_id} | score={score:.3f}]\n{c.text}" for c, score in hits
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a financial analyst assistant. Answer the user's question "
                    "using the provided context excerpts."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context_block}\n\nQuestion: {question}",
            },
        ]
        res = chat_completion(messages=messages)
        retrieved_docs = list(dict.fromkeys(c.doc_id for c, _ in hits))
        return PipelineAResponse(
            case_id=case["case_id"],
            question=question,
            answer=res.text,
            retrieved_doc_ids=retrieved_docs,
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
    # Pick 1 lookup, 1 scale trap, and 1 abstention trap for our quick smoke test
    chosen = [cases[0], cases[16], cases[-1]][:sample_limit]

    rag = BaselineRAGPipeline(top_k=3)
    n_chunks = rag.build_index()
    print(f"Indexed {n_chunks} naive chunks across 16 documents.\n")

    for c in chosen:
        out = rag.run_case(c)
        print(f"=== {out.case_id} ({c['slice_type']}) ===")
        print(f"Q: {out.question}")
        print(f"Expected: {c['expected_answer']} | should_abstain={c['should_abstain']} | required={c['required_sources']}")
        print(f"Retrieved docs: {out.retrieved_doc_ids}")
        print(f"Pipeline A Answer: {out.answer}")
        print(f"Latency: {out.latency_ms} ms | Tokens: {out.prompt_tokens}+{out.completion_tokens}\n")
        print(json.dumps(asdict(out), indent=2)[:450] + "\n")


if __name__ == "__main__":
    smoke_test()