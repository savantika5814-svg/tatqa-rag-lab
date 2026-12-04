from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

from openai import OpenAI

from src.config import OPENROUTER_BASE_URL, settings


@dataclass
class ChatResult:
    text: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    model: str


def get_openrouter_client() -> OpenAI:
    api_key = settings.require_api_key()
    return OpenAI(
        api_key=api_key,
        base_url=OPENROUTER_BASE_URL,
        default_headers={
            "HTTP-Referer": "https://github.com/tatqa-rag-lab",
            "X-Title": "TAT-QA RAG Benchmark Lab",
        },
    )


def embed_texts(texts: list[str], model: str | None = None) -> list[list[float]]:
    if not texts:
        return []
    client = get_openrouter_client()
    chosen_model = model or settings.embed_model
    resp = client.embeddings.create(model=chosen_model, input=texts)
    ordered = sorted(resp.data, key=lambda item: item.index)
    return [item.embedding for item in ordered]


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def chat_completion(
    messages: list[dict[str, Any]],
    model: str | None = None,
    temperature: float = 0.0,
) -> ChatResult:
    client = get_openrouter_client()
    chosen_model = model or settings.chat_model
    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model=chosen_model,
        messages=messages,
        temperature=temperature,
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0
    content = (resp.choices[0].message.content or "").strip()
    usage = resp.usage
    return ChatResult(
        text=content,
        latency_ms=round(latency_ms, 1),
        prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
        completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
        model=getattr(resp, "model", chosen_model) or chosen_model,
    )