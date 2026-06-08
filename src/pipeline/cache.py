"""Cache em 2 niveis: exact-match (SHA256) + semantic (cosine similarity).

Embeddings via Gemini (mesmo provider do RAG; Groq nao tem embeddings). TODO 5 preenchido.
Caso de uso IntelliSupport: operadores fazem as MESMAS perguntas tecnicas com frequencia
("o que e F002?", "motor quente e normal?") -> cache evita reprocessar no LLM.
"""

from __future__ import annotations

import hashlib
import os
from typing import Any

import numpy as np
from openai import OpenAI

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/openai/"


class ExactCache:
    """Cache por hash SHA256 da query. Captura replays exatos (~10-15% das queries)."""

    def __init__(self) -> None:
        self._store: dict[str, str] = {}

    @staticmethod
    def _key(query: str) -> str:
        return hashlib.sha256(query.strip().lower().encode()).hexdigest()

    def get(self, query: str) -> str | None:
        return self._store.get(self._key(query))

    def put(self, query: str, answer: str) -> None:
        self._store[self._key(query)] = answer

    def stats(self) -> dict[str, int]:
        return {"size": len(self._store)}


class SemanticCache:
    """Cache por similaridade de embedding. Captura parafrases (~20% adicional)."""

    def __init__(self, threshold: float = 0.92) -> None:
        self.threshold = threshold
        self._queries: list[str] = []
        self._embeddings: list[np.ndarray] = []
        self._answers: list[str] = []
        self.hits = 0
        self.misses = 0

        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("Configure GEMINI_API_KEY no .env (cache usa embeddings Gemini).")
        self._client = OpenAI(api_key=key, base_url=GEMINI_BASE)
        self._embed_model = os.environ.get("EMBED_MODEL", "gemini-embedding-001")

    def _embed(self, text: str) -> np.ndarray:
        r = self._client.embeddings.create(model=self._embed_model, input=text)
        return np.array(r.data[0].embedding)

    # ------------------------------------------------------------------ TODO 5
    def get(self, query: str) -> str | None:
        """Retorna resposta cacheada se houver pergunta anterior semanticamente similar."""
        if not self._queries:
            self.misses += 1
            return None
        e = self._embed(query)
        sims = [
            float(np.dot(e, em) / (np.linalg.norm(e) * np.linalg.norm(em)))
            for em in self._embeddings
        ]
        idx = int(np.argmax(sims))
        if sims[idx] >= self.threshold:
            self.hits += 1
            return self._answers[idx]
        self.misses += 1
        return None

    def put(self, query: str, answer: str) -> None:
        self._queries.append(query)
        self._embeddings.append(self._embed(query))
        self._answers.append(answer)

    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return round(self.hits / total, 3) if total else 0.0

    def stats(self) -> dict[str, Any]:
        return {"size": len(self._queries), "threshold": self.threshold,
                "hits": self.hits, "misses": self.misses, "hit_rate": self.hit_rate()}
