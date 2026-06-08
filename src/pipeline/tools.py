"""Function-calling / tool-use — tools do dominio do IntelliSupport.

Reaproveita o LAB-001. TODO 4 preenchido com DUAS tools de dominio:
  - classify_ticket(texto): categoriza o chamado (equipamento + severidade + prioridade)
  - lookup_sla(cliente):     consulta o SLA contratual do cliente (data/sla_data.json)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

_DATA = Path(__file__).resolve().parents[2] / "data"
_MODELS = _DATA / "models"


# ============================================================================
# TODO 4 — Tools especificas do dominio
# ============================================================================

# Prioridade derivada da severidade (taxonomia do dataset: critico/alto/medio/baixo)
_PRIO = {"critico": "P1", "alto": "P2", "medio": "P3", "baixo": "P4"}

# Modelos treinados (TF-IDF + LogReg), carregados de forma lazy.
_clf_cat = None
_clf_sev = None


def _load_models():
    """Carrega os classificadores treinados (categoria + severidade)."""
    global _clf_cat, _clf_sev
    if _clf_cat is None or _clf_sev is None:
        import joblib
        _clf_cat = joblib.load(_MODELS / "clf_categoria.joblib")
        _clf_sev = joblib.load(_MODELS / "clf_severidade.joblib")
    return _clf_cat, _clf_sev


def classify_ticket(texto: str) -> str:
    """Classifica um chamado por disciplina, severidade e prioridade.

    Usa um classificador TREINADO (TF-IDF + Logistic Regression) sobre o historico
    rotulado de chamados. Taxonomia de dominio: categoria = eletrica/mecanica/
    hidraulica/automacao/instrumentacao; severidade = critico/alto/medio/baixo.
    """
    try:
        cat_model, sev_model = _load_models()
    except FileNotFoundError:
        return ("ERROR: classificador nao treinado. Rode `python treinar_classificador.py` "
                "(precisa do dataset em data/chamados_sinteticos.csv).")
    categoria = str(cat_model.predict([texto])[0])
    severidade = str(sev_model.predict([texto])[0])
    prioridade = _PRIO.get(severidade, "P3")
    return f"OK categoria={categoria} severidade={severidade} prioridade={prioridade}"


def lookup_sla(cliente: str) -> str:
    """Consulta o SLA contratual do cliente na base sintetica (data/sla_data.json)."""
    f = _DATA / "sla_data.json"
    if not f.exists():
        return "ERROR: base de SLA nao encontrada"
    sla = json.loads(f.read_text(encoding="utf-8"))
    alvo = cliente.strip().lower()
    for nome, d in sla.items():
        if alvo and (alvo in nome.lower() or nome.lower() in alvo):
            return (f"OK cliente='{nome}' plano={d['plano']} tempo_resposta={d['tempo_resposta_h']}h "
                    f"cobertura={d['cobertura']} prioridade_base={d['prioridade_base']}")
    return f"NOT_FOUND: cliente '{cliente}' nao encontrado na base de SLA"


TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "classify_ticket",
            "description": "Classifica um chamado de manutencao por disciplina (eletrica, mecanica, "
                           "hidraulica, automacao, instrumentacao), severidade (critico/alto/medio/baixo) "
                           "e prioridade (P1-P4). Use quando o usuario descrever um problema/chamado.",
            "parameters": {
                "type": "object",
                "properties": {
                    "texto": {"type": "string", "description": "Texto do chamado/descricao do problema"},
                },
                "required": ["texto"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_sla",
            "description": "Consulta o SLA contratual de um cliente (plano, tempo de resposta, "
                           "cobertura, prioridade base). Use quando a pergunta envolver prazo, SLA "
                           "ou nome de cliente.",
            "parameters": {
                "type": "object",
                "properties": {
                    "cliente": {"type": "string", "description": "Nome do cliente, ex: 'PetroSul'"},
                },
                "required": ["cliente"],
            },
        },
    },
]


TOOL_REGISTRY: dict[str, Callable[..., str]] = {
    "classify_ticket": classify_ticket,
    "lookup_sla": lookup_sla,
}


def run_tool_call(name: str, arguments_json: str) -> str:
    """Executa uma tool call e retorna o resultado como string."""
    if name not in TOOL_REGISTRY:
        return f"ERROR: tool '{name}' nao registrada"
    try:
        kwargs = json.loads(arguments_json)
        return TOOL_REGISTRY[name](**kwargs)
    except Exception as e:
        return f"ERROR ao executar {name}: {e}"
