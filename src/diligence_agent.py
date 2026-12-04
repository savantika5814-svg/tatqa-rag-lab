from __future__ import annotations

import ast
import json
import operator
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from src.config import settings
from src.llm_client import chat_completion
from src.pipeline_b_contextual import ContextualCitedRAGPipeline, ContextualChunk, extract_json_object, tokenize


class AgentStepDecision(BaseModel):
    action: str = Field(
        ...,
        description="One of: 'search_corpus', 'read_document', 'calculate', 'final_answer'.",
    )
    query: str = Field(default="", description="Search query when action is 'search_corpus'.")
    doc_id: str = Field(default="", description="Exact doc_id when action is 'read_document'.")
    expression: str = Field(default="", description="Math expression when action is 'calculate'.")
    abstained: bool = Field(default=False, description="True only when action is 'final_answer' and info is missing.")
    answer: str = Field(default="", description="Final response when action is 'final_answer'.")
    citations: list[str] = Field(default_factory=list, description="Exact doc_ids supporting the final answer.")
    reason: str = Field(default="", description="Brief 1-line rationale for this step.")


@dataclass
class TraceEvent:
    step: int
    action: str
    detail: str
    observation_preview: str


@dataclass
class AgentRunResult:
    question: str
    abstained: bool
    answer: str
    citations: list[str]
    steps: list[TraceEvent] = field(default_factory=list)
    total_latency_ms: float = 0.0
    total_tokens: int = 0


_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def safe_eval_math(expr: str) -> str:
    cleaned = expr.replace(",", "").strip()
    node = ast.parse(cleaned, mode="eval").body

    def _eval(n: ast.AST) -> float:
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return float(n.value)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _SAFE_OPS:
            return _SAFE_OPS[type(n.op)](_eval(n.operand))
        if isinstance(n, ast.BinOp) and type(n.op) in _SAFE_OPS:
            left = _eval(n.left)
            right = _eval(n.right)
            if isinstance(n, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
                raise ZeroDivisionError("division by zero")
            return _SAFE_OPS[type(n.op)](left, right)
        raise ValueError(f"Unsupported expression element: {type(n).__name__}")

    val = _eval(node)
    return str(round(val, 6))


class FinancialDiligenceAgent:
    def __init__(
        self,
        corpus_dir: Path | None = None,
        max_steps: int = 4,
        extra_docs: dict[str, str] | None = None,
    ) -> None:
        self.corpus_dir = corpus_dir or settings.corpus_dir
        self.max_steps = max_steps
        self.extra_docs = extra_docs or {}
        self.docs: dict[str, str] = {}
        self.retriever = ContextualCitedRAGPipeline(corpus_dir=self.corpus_dir, top_k=4)

    def prepare(self) -> None:
        self.docs = {p.stem: p.read_text(encoding="utf-8") for p in sorted(self.corpus_dir.glob("*.md"))}
        self.retriever.build_index()

        # Index any in-memory Small Doc inputs without touching data/corpus on disk
        for doc_id, content in self.extra_docs.items():
            cleaned = content.strip()
            if not cleaned:
                continue
            self.docs[doc_id] = cleaned
            for idx in range(0, len(cleaned), 900):
                piece = cleaned[idx : idx + 900]
                ctx_text = f"[DOCUMENT: {doc_id} | SCALE: check-doc | SECTION: Small Doc | TOPIC: User-supplied small document]\n{piece}"
                self.retriever.chunks.append(
                    ContextualChunk(
                        chunk_id=f"{doc_id}::small{idx // 900:02d}",
                        doc_id=doc_id,
                        section="Small Doc",
                        scale="check-doc",
                        raw_text=piece,
                        contextual_text=ctx_text,
                    )
                )
        if self.extra_docs:
            from src.llm_client import embed_texts

            self.retriever.embeddings = embed_texts([c.contextual_text for c in self.retriever.chunks])

    def _tool_search(self, query: str) -> str:
        hits = self.retriever.hybrid_retrieve(query)
        lines = []
        for c, score in hits:
            lines.append(f"[{c.doc_id} | {c.chunk_id} | score={score:.3f}]\n{c.contextual_text[:700]}")
        return "\n---\n".join(lines) if lines else "No matching chunks found."

    def _tool_read_doc(self, doc_id: str) -> str:
        if doc_id in self.docs:
            return self.docs[doc_id][:2500]
        matches = [k for k in self.docs if doc_id in k]
        if matches:
            chosen = matches[0]
            return f"(Matched {chosen})\n" + self.docs[chosen][:2500]
        return f"Document '{doc_id}' not found. Available IDs: {list(self.docs.keys())[:8]}..."

    def run(self, question: str) -> AgentRunResult:
        if not self.docs:
            self.prepare()

        scratchpad: list[str] = []
        trace: list[TraceEvent] = []
        seen_docs: list[str] = []
        total_latency = 0.0
        total_tokens = 0

        system_prompt = (
            "You are a disciplined financial diligence agent working over a TAT-QA corpus plus optional Small Doc inputs.\n"
            "Available actions:\n"
            "- 'search_corpus': set `query` to search hybrid chunks.\n"
            "- 'read_document': set `doc_id` to inspect a full document (table + footnotes + scale).\n"
            "- 'calculate': set `expression` (basic arithmetic only, e.g., '(13871+12604+12913+13264+13535)/5').\n"
            "- 'final_answer': provide `answer`, `abstained` (bool), and `citations` (list of exact doc_ids used).\n\n"
            "Rules:\n"
            "1. Ground every figure, scale/unit (millions, thousands, percent), and footnote in inspected corpus text.\n"
            "2. If the requested information is genuinely absent after searching, set abstained=true and citations=[].\n"
            "3. Respond ONLY with valid JSON matching AgentStepDecision schema."
        )

        doc_id_pattern = r"\[(" + "|".join(re.escape(k) for k in sorted(self.docs.keys(), key=len, reverse=True)) + r")" if self.docs else r"\[(tatqa_[a-zA-Z0-9_]+)"

        for step_num in range(1, self.max_steps + 1):
            user_prompt = (
                f"Question: {question}\n"
                f"Known doc_ids inspected/seen: {seen_docs}\n\n"
                f"Investigation Log:\n" + ("\n\n".join(scratchpad) if scratchpad else "(No steps taken yet)")
            )
            res = chat_completion(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
            )
            total_latency += res.latency_ms
            total_tokens += res.prompt_tokens + res.completion_tokens

            try:
                decision = AgentStepDecision.model_validate(extract_json_object(res.text))
            except Exception:
                return AgentRunResult(
                    question=question,
                    abstained=False,
                    answer=res.text,
                    citations=seen_docs[:2],
                    steps=trace,
                    total_latency_ms=round(total_latency, 1),
                    total_tokens=total_tokens,
                )

            if decision.action == "final_answer":
                valid_cits = [c for c in dict.fromkeys(decision.citations) if c in self.docs]
                if decision.abstained:
                    valid_cits = []
                trace.append(
                    TraceEvent(
                        step=step_num,
                        action="final_answer",
                        detail=decision.reason or "Produced grounded final answer",
                        observation_preview=f"abstained={decision.abstained}, citations={valid_cits}",
                    )
                )
                return AgentRunResult(
                    question=question,
                    abstained=decision.abstained,
                    answer=decision.answer,
                    citations=valid_cits,
                    steps=trace,
                    total_latency_ms=round(total_latency, 1),
                    total_tokens=total_tokens,
                )

            if decision.action == "search_corpus":
                q = decision.query or question
                obs = self._tool_search(q)
                for m in re.findall(doc_id_pattern, obs):
                    if m in self.docs and m not in seen_docs:
                        seen_docs.append(m)
                scratchpad.append(f"Step {step_num} [search_corpus('{q}')]:\n{obs}")
                trace.append(
                    TraceEvent(
                        step=step_num,
                        action="search_corpus",
                        detail=f"query='{q}'",
                        observation_preview=obs[:260].replace("\n", " "),
                    )
                )
            elif decision.action == "read_document":
                did = decision.doc_id.strip()
                obs = self._tool_read_doc(did)
                if did in self.docs and did not in seen_docs:
                    seen_docs.append(did)
                scratchpad.append(f"Step {step_num} [read_document('{did}')]:\n{obs}")
                trace.append(
                    TraceEvent(
                        step=step_num,
                        action="read_document",
                        detail=f"doc_id='{did}'",
                        observation_preview=obs[:260].replace("\n", " "),
                    )
                )
            elif decision.action == "calculate":
                expr = decision.expression.strip()
                try:
                    calc_out = safe_eval_math(expr)
                    obs = f"{expr} = {calc_out}"
                except Exception as exc:
                    obs = f"Calculation error for '{expr}': {exc}"
                scratchpad.append(f"Step {step_num} [calculate('{expr}')]:\n{obs}")
                trace.append(
                    TraceEvent(
                        step=step_num,
                        action="calculate",
                        detail=f"expr='{expr}'",
                        observation_preview=obs,
                    )
                )
            else:
                scratchpad.append(f"Step {step_num} [unknown action '{decision.action}']: use a valid action.")

        fallback_res = chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": "Summarize the best grounded answer from the investigation log, or state clearly if missing.",
                },
                {
                    "role": "user",
                    "content": f"Question: {question}\n\nLog:\n" + "\n\n".join(scratchpad),
                },
            ],
            temperature=0.0,
        )
        total_latency += fallback_res.latency_ms
        total_tokens += fallback_res.prompt_tokens + fallback_res.completion_tokens
        return AgentRunResult(
            question=question,
            abstained=False,
            answer=fallback_res.text,
            citations=seen_docs[:2],
            steps=trace,
            total_latency_ms=round(total_latency, 1),
            total_tokens=total_tokens,
        )