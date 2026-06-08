"""Model routing cheap-first com fallback (IntelliSupport).

Estrategia: comeca barato (Groq llama-3.1-8b-instant) e escala para o premium
(llama-3.3-70b-versatile) quando a CONFIANCA do retrieval e baixa (distancia alta)
ou quando a query e claramente complexa. TODO 6 preenchido.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from openai import OpenAI

GROQ_BASE = "https://api.groq.com/openai/v1"


@dataclass(frozen=True)
class RouteDecision:
    model: str
    complexity: str  # "simple" | "complex"
    reason: str


def _models() -> tuple[str, str]:
    cheap = os.environ.get("CHEAP_MODEL", "llama-3.1-8b-instant")
    premium = os.environ.get("PREMIUM_MODEL", "llama-3.3-70b-versatile")
    return cheap, premium


# ------------------------------------------------------------------ TODO 6
def classify_complexity(query: str) -> RouteDecision:
    """Heuristica simples de complexidade da query (cheap vs premium)."""
    cheap, premium = _models()
    q = query.lower().strip()
    complexas = ("explique", "compare", "analise", "analisar", "projete", "por que",
                 "porque", "diagnostique", "passo a passo", "detalhe", "como resolver")
    if any(w in q for w in complexas):
        return RouteDecision(premium, "complex", "query pede raciocinio/explicacao -> premium")
    if len(query) < 60 and q.endswith("?"):
        return RouteDecision(cheap, "simple", "pergunta curta e direta -> cheap")
    return RouteDecision(cheap, "simple", "default cheap-first")


def route(query: str, top_distance: float | None = None, dist_threshold: float | None = None) -> RouteDecision:
    """Decisao de routing do IntelliSupport.

    Sinal PRIMARIO = confianca do retrieval (distancia do melhor chunk). Reaproveita a
    licao do lab 04: distancia alta = baixa confianca -> escala para o modelo premium,
    que erra menos quando o contexto e fraco. Sinal secundario = complexidade da query.
    """
    cheap, premium = _models()
    thr = dist_threshold if dist_threshold is not None else float(os.environ.get("CONF_DIST_THRESHOLD", "0.55"))
    if top_distance is not None and top_distance > thr:
        return RouteDecision(
            premium, "complex",
            f"baixa confianca no retrieval (dist={top_distance:.2f} > {thr}) -> escala p/ premium",
        )
    return classify_complexity(query)


def make_client() -> OpenAI:
    """Cliente OpenAI-compatible do provider de geracao (Groq)."""
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise RuntimeError("Configure GROQ_API_KEY no .env.")
    return OpenAI(api_key=key, base_url=GROQ_BASE)
