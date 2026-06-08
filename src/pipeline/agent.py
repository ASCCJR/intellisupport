"""Agente single-turn do IntelliSupport — integra RAG + tool-use (LAB-001 + 02).

O LLM recebe 3 tools e decide quando usar cada uma, num loop tool -> LLM -> tool:
  - search_kb     : busca na base de conhecimento (RAG; reusa pipeline.retrieve)
  - classify_ticket: classifica o chamado (equipamento/severidade/prioridade)
  - lookup_sla    : consulta o SLA do cliente

Routing: a confianca da 1a busca (distancia) escolhe o modelo (cheap-first).
"""

from __future__ import annotations

import json
import os

from src.pipeline.routing import route
from src.pipeline.tools import TOOLS, run_tool_call

SYSTEM = """Voce e o IntelliSupport, assistente de suporte tecnico para manutencao industrial.

Ferramentas:
- search_kb: busca na base de conhecimento (manuais, procedimentos de diagnostico, historico).
  Use para QUALQUER duvida tecnica antes de responder.
- classify_ticket: classifica um chamado (equipamento, severidade, prioridade). Use quando o
  usuario descrever um problema/chamado.
- lookup_sla: consulta o SLA contratual do cliente. Use quando envolver prazo, SLA ou cliente.

Como responder (anti-alucinacao):
- Use as ferramentas necessarias e responda com base no RESULTADO delas (nao no seu conhecimento proprio).
- Duvida tecnica: chame search_kb e cite a fonte [arquivo:pagina]. Se o search_kb NAO trouxer trecho
  relevante E nenhuma outra ferramenta ajudar, responda exatamente:
  "Nao encontrado na base de conhecimento. Sugiro abrir um chamado." e pare.
- Chamado/SLA: use classify_ticket e/ou lookup_sla e RESUMA o resultado na resposta (categoria,
  severidade, prioridade; e plano + tempo de resposta do SLA quando houver cliente).
- NUNCA invente numeros, codigos ou fatos que nao vieram de uma ferramenta.
- Seja direto e pratico (o usuario e tecnico/operador)."""

REFUSAL = "Nao encontrado na base de conhecimento. Sugiro abrir um chamado para um tecnico especializado."

_SEARCH_KB_SCHEMA = {
    "type": "function",
    "function": {
        "name": "search_kb",
        "description": "Busca trechos relevantes na base de conhecimento tecnica (RAG). "
                       "Retorna trechos com referencia [arquivo:pagina].",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "o que buscar na base"}},
            "required": ["query"],
        },
    },
}


def run_agent(pipeline, user_message: str, max_iters: int = 4) -> dict:
    """Roda o agente com RAG + tools. Retorna {answer, sources, tools_used, model_used, confidence, routing_reason}."""
    # Routing cheap-first por confianca: usa a distancia da 1a busca como sinal.
    pre = pipeline.retrieve(user_message, k=5)
    top_distance = pre[0]["distance"] if pre else 1.0
    confidence = round(max(0.0, 1.0 - top_distance), 3)
    decision = route(user_message, top_distance=top_distance)
    model = decision.model

    # Guard deterministico anti-alucinacao: distancia muito alta = claramente fora da base.
    # Recusa sem chamar o LLM (garante 0 alucinacao + custo zero nesse caso).
    hard_refuse = float(os.environ.get("CONF_HARD_REFUSE_DIST", "0.78"))
    if top_distance > hard_refuse:
        return _result(REFUSAL, [], [], model, confidence,
                       f"fora da base (dist={top_distance:.2f} > {hard_refuse}) -> recusa direta")

    tools = [_SEARCH_KB_SCHEMA, *TOOLS]
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user_message},
    ]
    sources: list[tuple[str, int]] = []
    tools_used: list[str] = []

    for _ in range(max_iters):
        resp = pipeline.client.chat.completions.create(
            model=model, messages=messages, tools=tools, tool_choice="auto", temperature=0.0
        )
        msg = resp.choices[0].message
        messages.append(msg.model_dump(exclude_unset=True))

        if not msg.tool_calls:
            return _result(msg.content or "", sources, tools_used, model, confidence, decision.reason)

        for call in msg.tool_calls:
            fn = call.function.name
            tools_used.append(fn)
            if fn == "search_kb":
                try:
                    q = json.loads(call.function.arguments or "{}").get("query", user_message)
                except Exception:
                    q = user_message
                hits = pipeline.retrieve(q, k=5)
                sources.extend((h["source"], h["page"]) for h in hits)
                result = "\n\n---\n\n".join(
                    f"[{h['source']}:p{h['page']}]\n{h['text']}" for h in hits
                ) or "NOT_FOUND: nada relevante na base"
            else:
                result = run_tool_call(fn, call.function.arguments or "{}")
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

    return _result("[ERROR] limite de iteracoes do agente atingido", sources, tools_used,
                   model, confidence, decision.reason)


def _result(answer, sources, tools_used, model, confidence, reason) -> dict:
    # dedupe preservando ordem
    src = list(dict.fromkeys(sources))
    return {
        "answer": answer,
        "sources": src,
        "tools_used": tools_used,
        "model_used": model,
        "confidence": confidence,
        "routing_reason": reason,
    }
