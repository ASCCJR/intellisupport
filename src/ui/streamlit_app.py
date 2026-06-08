"""IntelliSupport — UI Streamlit (deploy 1-click no Streamlit Cloud).

Dois modos (sidebar): Assistente (RAG + tools + cache + routing) e Dashboard (analitico).
"""

from __future__ import annotations

import sys
from pathlib import Path

from dotenv import load_dotenv

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

load_dotenv()

import streamlit as st  # noqa: E402

from src.observability.trace import log_event, trace  # noqa: E402
from src.pipeline.agent import run_agent  # noqa: E402
from src.pipeline.cache import ExactCache, SemanticCache  # noqa: E402
from src.pipeline.rag import build_rag_pipeline  # noqa: E402
from src.ui.dashboard import render_dashboard  # noqa: E402

st.set_page_config(page_title="IntelliSupport", page_icon=":wrench:", layout="centered")

st.title(":wrench: IntelliSupport")
st.caption("Assistente de suporte tecnico para manutencao industrial — RAG + tool-use sobre a base de conhecimento.")

modo = st.sidebar.radio("Modo", ["Assistente", "Dashboard"])


@st.cache_resource
def get_pipeline():
    return build_rag_pipeline(corpus_dir=str(_ROOT / "data" / "corpus"))


@st.cache_resource
def get_exact_cache():
    return ExactCache()


@st.cache_resource
def get_semantic_cache():
    return SemanticCache(threshold=0.92)


# ===================================================================== DASHBOARD
if modo == "Dashboard":
    render_dashboard()
    st.stop()


# ===================================================================== ASSISTENTE
with st.spinner("Inicializando pipeline (indexando corpus na 1a vez)..."):
    pipeline = get_pipeline()
    exact_cache = get_exact_cache()
    semantic_cache = get_semantic_cache()

with st.sidebar:
    st.divider()
    st.header("Metricas")
    st.metric("Chunks indexados", pipeline.collection.count())
    st.metric("Cache (exact + semantic)", exact_cache.stats()["size"] + semantic_cache.stats()["size"])
    st.metric("Hit-rate semantic", f"{semantic_cache.hit_rate():.0%}")
    st.caption("Exemplos:")
    st.markdown(
        "- O que significa o codigo F002 no inversor?\n"
        "- Motor esta quente, e normal?\n"
        "- Classifique: bomba sem vazao e barulho de cascalho\n"
        "- Qual o SLA do cliente PetroSul?"
    )
    if st.button("Limpar caches"):
        get_exact_cache.clear()
        get_semantic_cache.clear()
        st.success("Caches limpos. Recarregue a pagina.")


query = st.text_input("Pergunta ou descricao do chamado:",
                      placeholder="Ex: o inversor mostra F002 ao parar a esteira, o que fazer?")

if query:
    with trace("query_handle", query=query) as ctx:
        trace_id = ctx["trace_id"]

        cached = exact_cache.get(query)
        if cached:
            st.success("Cache hit (exact) — resposta reaproveitada, custo zero de LLM")
            st.write(cached)
            log_event("cache_hit", trace_id=trace_id, layer="exact")
            st.stop()

        cached = semantic_cache.get(query)
        if cached:
            st.success("Cache hit (semantic) — pergunta parafraseada de uma anterior")
            st.write(cached)
            log_event("cache_hit", trace_id=trace_id, layer="semantic")
            st.stop()

        with st.spinner("Consultando a base e ferramentas..."):
            result = run_agent(pipeline, query)

        st.write(result["answer"])

        cols = st.columns(3)
        cols[0].metric("Confianca retrieval", f"{result['confidence']:.2f}")
        cols[1].metric("Modelo", result["model_used"].split("-")[1] if "-" in result["model_used"] else result["model_used"])
        cols[2].metric("Tools usadas", len(result["tools_used"]))
        st.caption(f"Routing: {result['routing_reason']}  |  tools: {result['tools_used'] or 'nenhuma'}")

        if result.get("sources"):
            with st.expander("Fontes citadas"):
                for source, page in result["sources"]:
                    st.write(f"- `{source}:p{page}`")

        exact_cache.put(query, result["answer"])
        semantic_cache.put(query, result["answer"])
        log_event("answer_generated", trace_id=trace_id,
                  model=result["model_used"], tools=result["tools_used"],
                  sources=len(result.get("sources", [])))

st.divider()
st.caption("IntelliSupport — projeto-portfolio (Mod4). Dados sinteticos. Stack: Groq (geracao) + Gemini (embeddings) + Chroma.")
