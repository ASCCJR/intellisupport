"""Dashboard analitico do IntelliSupport (Modulo 3 da proposta).

Le o dataset sintetico de chamados (data/chamados_sinteticos.csv) e mostra os
indicadores que justificam o valor do produto: volume, SLA, CSAT e o potencial
de deflexao (chamados de baixa complexidade = candidatos a automacao).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

_CSV = Path(__file__).resolve().parents[2] / "data" / "chamados_sinteticos.csv"


@st.cache_data
def _load() -> pd.DataFrame | None:
    if not _CSV.exists():
        return None
    return pd.read_csv(_CSV)


def render_dashboard() -> None:
    st.subheader("Dashboard analitico de chamados")
    st.caption("Dados sinteticos — visao de gestao para a triagem de suporte.")

    df = _load()
    if df is None:
        st.warning("Dataset ainda nao gerado. Rode `python gerar_dataset.py` na raiz do projeto.")
        return

    # --- KPIs ---
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Chamados", f"{len(df):,}".replace(",", "."))
    c2.metric("SLA cumprido", f"{df['sla_cumprido'].mean():.0%}")
    c3.metric("CSAT medio", f"{df['satisfacao_csat'].mean():.2f}")
    c4.metric("Reabertos", f"{df['reaberto'].mean():.0%}")

    # --- Valor do produto: potencial de deflexao ---
    baixa = (df["complexidade"] == "baixa").mean()
    st.info(
        f"**{baixa:.0%}** dos chamados sao de **baixa complexidade** — candidatos a deflexao "
        f"automatica pelo assistente RAG. Esse e o valor central: liberar tecnico especializado."
    )

    # --- Distribuicoes (barras HORIZONTAIS -> rotulos legiveis) ---
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Por categoria**")
        st.bar_chart(df["categoria"].value_counts(), horizontal=True)
        st.markdown("**Por severidade**")
        st.bar_chart(df["severidade"].value_counts(), horizontal=True)
    with col_b:
        st.markdown("**Por segmento**")
        st.bar_chart(df["segmento"].value_counts(), horizontal=True)
        st.markdown("**Por canal de entrada**")
        st.bar_chart(df["canal"].value_counts(), horizontal=True)

    # --- SLA por tipo de contrato (cruza valor de negocio) ---
    st.markdown("**SLA cumprido por tipo de contrato**")
    st.bar_chart(df.groupby("tipo_contrato")["sla_cumprido"].mean(), horizontal=True)

    with st.expander("Amostra do dataset (10 chamados)"):
        cols = ["id", "cliente", "equipamento_tipo", "categoria", "severidade",
                "complexidade", "sla_cumprido", "satisfacao_csat"]
        st.dataframe(df[cols].head(10), use_container_width=True)
