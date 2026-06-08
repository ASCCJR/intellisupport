"""Smoke test end-to-end do IntelliSupport: pipeline + tools + agente + cache."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dotenv import load_dotenv

load_dotenv()

from src.pipeline.agent import run_agent
from src.pipeline.cache import SemanticCache
from src.pipeline.rag import build_rag_pipeline
from src.pipeline.tools import classify_ticket, lookup_sla

print("== build pipeline (indexa corpus na 1a vez) ==")
p = build_rag_pipeline(corpus_dir="data/corpus")
print("chunks indexados:", p.collection.count())

print("\n== tools diretas ==")
print(" classify:", classify_ticket("o inversor mostra F007 e religa em curto"))
print(" sla:", lookup_sla("PetroSul"))

print("\n== RAG answer (routing por confianca) ==")
r = p.answer("O que significa o codigo F002 no inversor?")
print(f" model={r['model_used']} | conf={r['confidence']} | reason={r['routing_reason']}")
print(" resp:", (r["answer"] or "")[:260].replace("\n", " "))

print("\n== agente (tool-use) — duvida tecnica ==")
a = run_agent(p, "O inversor mostra F002 ao parar a esteira, o que fazer?")
print(f" model={a['model_used']} | tools={a['tools_used']} | conf={a['confidence']}")
print(" resp:", (a["answer"] or "")[:360].replace("\n", " "))
print(" fontes:", a["sources"][:3])

print("\n== agente — chamado + SLA ==")
a2 = run_agent(p, "Classifique este chamado e diga o SLA do cliente PetroSul: bomba com barulho de cascalho e sem vazao")
print(f" tools={a2['tools_used']}")
print(" resp:", (a2["answer"] or "")[:360].replace("\n", " "))

print("\n== cache semantico (parafrase) ==")
sc = SemanticCache(threshold=0.92)
sc.put("O que significa F002 no inversor?", "F002 = sobretensao no barramento CC; aumentar tempo de desaceleracao.")
hit = sc.get("o que e o codigo F002 do inversor?")
print(" hit parafrase:", "SIM" if hit else "NAO", "->", hit)

print("\nSMOKE TEST OK")
