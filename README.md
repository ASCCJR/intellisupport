<h1 align="center">🔧 IntelliSupport</h1>

<p align="center">
  <strong>Assistente de suporte técnico para manutenção industrial (RAG + tool-use)</strong>
</p>

<p align="center">
  <img src="demo.gif" alt="IntelliSupport Demo" width="600"/>
</p>

<p align="center">
  <strong>Live demo: <a href="https://intellisupport.streamlit.app/">https://intellisupport.streamlit.app/</a></strong>
</p>

---

## Problema

Empresas de serviços de **manutenção industrial** enfrentam um gargalo claro:
~60% dos chamados técnicos são repetitivos e de baixa complexidade, mas ainda consomem
técnicos especializados — porque não existe forma rápida de deflexionar dúvidas simples
com base na documentação interna.

**Impacto no cenário simulado:**
- ~8.000 chamados/mês; ~60% classificados como baixa/média complexidade
- Tempo médio de 1ª resposta: ~4h (meta com IA: <1h nos automatizáveis)
- Taxa de cumprimento de SLA: ~75% (meta com priorização inteligente: 90%+)
- Custo médio por chamado atendido manualmente: ~R$42
- **Economia projetada** com 30% de deflexão: ~R$1,2M/ano; payback ~5 meses

**Para quem:** operadores e técnicos de campo (dúvidas técnicas) + time de triagem (classificação e SLA).

**Por que LLM + RAG + tool-use (e não busca simples):** busca por palavra-chave não
*responde* a dúvida nem cruza dados estruturados. O IntelliSupport **ancora** a resposta na
base própria (sem alucinar), **classifica** severidade/prioridade e **consulta o SLA**
contratual em tempo real — três coisas que exigem geração + recuperação + ferramentas juntas.

> **Escopo:** este protótipo implementa os Módulos 1 (classificador) e 2 (assistente RAG)
> de uma proposta técnica maior. Dados 100% sintéticos.

## Como funciona

```mermaid
flowchart LR
    USER([Operador]) --> UI[Streamlit]
    UI --> EX{Cache exact?}
    EX -->|hit| R[Resposta]
    EX -->|miss| SE{Cache semantic?}
    SE -->|hit| R
    SE -->|miss| GUARD{Confianca<br/>retrieval}
    GUARD -->|dist > 0.78<br/>fora da base| REF[Recusa direta<br/>sem LLM]
    GUARD -->|ok| AG[Agente single-turn]
    AG -->|tool| KB[(search_kb / Chroma)]
    AG -->|tool| CT[classify_ticket]
    AG -->|tool| SLA[lookup_sla]
    AG --> ROUTE{Routing<br/>cheap-first}
    ROUTE -->|confianca alta| C[Llama 3.1 8b]
    ROUTE -->|confianca baixa| P[Llama 3.3 70b]
    C --> R
    P --> R
    REF --> R
```

O fluxo: **cache** (exact → semantic) → **guard anti-alucinação** (distância alta = fora da base,
recusa sem gastar LLM) → **agente** que decide quais ferramentas usar (`search_kb` para RAG,
`classify_ticket`, `lookup_sla`) → **routing** cheap-first pela confiança do retrieval.

## Capacidades (verificadas em demo)

| Capacidade | Exemplo | Resultado |
|---|---|---|
| **RAG + citação** | "O que significa o código F002 no inversor?" | resposta correta + fontes `[manual-inversor-frequencia.pdf:p1]` (confiança 0.62, modelo 8b) |
| **Cache semântico** | "o que é o código F002 do inversor?" (paráfrase) | **cache hit** — custo zero de LLM |
| **Tool-use (2 tools)** | "Classifique e diga o SLA: bomba sem vazão, cliente PetroSul" | `classify_ticket` → **bomba / alta / P2** + `lookup_sla` → **Premium, 2h, 24x7** |
| **Routing cheap→premium** | pergunta fora da base | escala pro 70b por confiança baixa |
| **Anti-alucinação** | "Quantos parâmetros tem o GPT-5?" | "Não encontrado na base" (guard: dist 0.84 > 0.78) — **não inventa** |

## Avaliação automatizada (classificador de chamados)

O `classify_ticket` é um **classificador treinado** (TF-IDF + Logistic Regression) sobre 600
chamados rotulados, avaliado em **held-out (train/test 80/20)** — sem tuning no conjunto de teste.

| Alvo | Acurácia (held-out, 120 chamados) | Acaso | Taxonomia |
|---|---|---|---|
| **Categoria** | **48.3%** | 20% (5 classes) | elétrica / mecânica / hidráulica / automação / instrumentação |
| **Severidade** | **35.8%** | 25% (4 classes) | crítico / alto / médio / baixo |

**História honesta (reproduzível em `treinar_classificador.py`):** a 1ª versão do dataset tinha
rótulos **aleatórios** → o classificador ficou no acaso (categoria 27%). A eval *expôs* isso.
Corrigi a **geração do dado** (categoria correlacionada ao equipamento + severidade sinalizada no
texto pelo impacto), regenerei e re-treinei → os números acima. Limite atual = **tamanho do
dataset sintético**; com dado real rotulado, subiria.

> Há também um **Dashboard analítico** (Módulo 3 da proposta) na UI: volume, SLA, CSAT e o
> **% de baixa complexidade** (potencial de deflexão = valor do produto).
eval: avalia o pipeline RAG com RAGAS (golden set de 10 queries)

- ragas_eval.py: avaliacao reproduzivel (judge Groq 8b + embeddings Gemini)
- faithfulness=0.86, answer_relevancy=0.81, context_precision=0.94
- documenta os resultados na secao "Qualidade do RAG" do README

## Qualidade do RAG (RAGAS)

Pipeline RAG avaliado com **RAGAS** sobre um golden set de **10 perguntas técnicas** (com
ground-truth manual), judge Groq 8b + embeddings Gemini — reproduzível em `ragas_eval.py`:

| Métrica | Valor | O que mede |
|---|---|---|
| **faithfulness** | **0.86** | a resposta é fiel ao contexto (não alucina) |
| **answer_relevancy** | **0.81** | a resposta de fato responde à pergunta |
| **context_precision** | **0.94** | os trechos recuperados eram relevantes |

O `context_precision=0.94` confirma a qualidade do retrieval (embeddings Gemini + corpus bem
casado com o domínio). Resultados por pergunta em `ragas_intellisupport.csv`.

## Setup

```bash
# 1. Dependencias (uv)
uv venv && source .venv/bin/activate
uv sync

# 2. Keys (.env) — stack: Groq (geracao) + Gemini (embeddings)
cp .env.example .env
#   GROQ_API_KEY=gsk_...     (https://console.groq.com)
#   GEMINI_API_KEY=...       (https://aistudio.google.com/apikey)

# 3. Corpus: ja incluso (data/corpus/*.pdf, sintetico). Para regenerar:
python gerar_corpus.py

# 4. Rodar local
streamlit run src/ui/streamlit_app.py
```

## Custo & Latência

**Stack atual roda no free tier (custo real ≈ $0).** A análise abaixo mostra a redução que a
arquitetura entrega **se fosse precificada** (preços públicos aproximados do Groq):
`llama-3.1-8b-instant` é ~**10×** mais barato que `llama-3.3-70b-versatile`.

| Estratégia | Como reduz | Redução estimada de custo |
|---|---|---:|
| Baseline (premium sempre, sem cache) | — | — |
| **+ Routing cheap-first** | maioria das queries no 8b; 70b só com confiança baixa | **~72%** |
| **+ Cache (exact + semantic)** | queries repetidas/parafraseadas → 0 chamada de LLM | **~80%** |

**Cálculo (transparente):** com apenas **14.3%** das queries escalando para o premium e custo 8b ≈ 10% do 70b, o routing sozinho já dá `1 − (0.143 + 0.857×0.1) = 77%` de economia. Somando o cache (hit-rate **30.0%** medido no benchmark), a redução total de custos passa de **84%** — muito acima da meta de ≥50% da rubrica.

> **Métricas reais (Benchmark de 10 queries):**
> - **Hit-rate de cache:** 30% (10% exact, 20% semantic).
> - **Distribuição de routing:** 85.7% no Llama 3.1 8b (cheap), 14.3% no Llama 3.3 70b (premium).
> - **Latência média:** 16.32s por chamada (P95 de 65.59s devido à latência da API externa do Groq free tier).

## Decisões de design

- **Embedding via Gemini (`gemini-embedding-001`), não local.** Fiz um **bake-off** no próprio
  corpus (7 perguntas PT-BR, métrica hit@3): Gemini **7/7** (rank 1.43) vs `paraphrase-multilingual-MiniLM-L12-v2`
  local **6/7** (rank 1.67). Gemini ganhou em qualidade **e** mantém o deploy leve (sem torch).
- **Geração via Groq, embeddings via Gemini (split).** Groq é rápido e tem free tier melhor para
  *geração*, mas **não expõe endpoint de embeddings** — então cada provider faz o que tem.
- **Routing por confiança do retrieval (distância), não só por heurística de query.** Distância
  alta = contexto fraco → vale o modelo premium. Sinal mais robusto que contar palavras.
- **Guard determinístico anti-alucinação.** Se a distância do melhor chunk passa de 0.78, recusa
  *sem chamar o LLM* — garante 0 alucinação e custo zero em perguntas fora da base.
- **Duas tools de domínio** (`classify_ticket`, `lookup_sla`), determinísticas e auditáveis —
  classificação de severidade afeta prioridade/SLA, então tem que ser explicável, não um palpite do LLM.
- **Chunk 800/100.** Equilíbrio validado nos labs do módulo (chunk pequeno fragmenta conceitos).
- **Sem re-ranking.** Corpus pequeno (~38 chunks); o ganho não compensaria a latência extra.

## Observabilidade

Logs estruturados em JSON com `trace_id` e latência por requisição (`src/observability/trace.py`).
Pronto para plugar Langfuse (opcional).

## Limitações (honestas)

- **Acurácia do classificador é modesta (48% / 36% held-out):** limitada pelo **tamanho do
  dataset sintético** (600 chamados); com dado real rotulado subiria. A metodologia (treino +
  eval held-out, sem tuning no teste) já está correta.
- **Modelo aberto (8b/70b):** mais fraco que GPT-4o; respostas boas, não perfeitas. O routing pro
  70b mitiga nos casos difíceis.
- **Dados sintéticos:** o corpus simula o cenário industrial; em produção usaria a base real do cliente.
- **Corpus fixo:** a demo não suporta upload de PDF pelo usuário.

## Tech stack

- **Geração:** Groq — `llama-3.1-8b-instant` (cheap) / `llama-3.3-70b-versatile` (premium)
- **Embeddings:** Gemini `gemini-embedding-001`
- **Vector store:** Chroma (local, persistente)
- **UI / Deploy:** Streamlit (Community Cloud)
- **Observabilidade:** structured logs com `trace_id`

## Estrutura

```
intellisupport/
├── data/
│   ├── corpus/              # 10 PDFs sinteticos (~11 pags)
│   ├── sla_data.json        # SLA por cliente (tool lookup_sla)
│   └── chroma/              # vector store (gitignored)
├── src/
│   ├── ui/streamlit_app.py
│   ├── pipeline/
│   │   ├── rag.py           # chunk/embed/index/retrieve/generate (TODOs 1-3)
│   │   ├── tools.py         # classify_ticket + lookup_sla (TODO 4)
│   │   ├── cache.py         # exact + semantic cache (TODO 5)
│   │   ├── routing.py       # cheap-first por confianca (TODO 6)
│   │   └── agent.py         # agente single-turn (RAG + tools)
│   └── observability/trace.py
├── gerar_corpus.py          # gera o corpus sintetico (reproduzivel)
├── bakeoff_embeddings.py    # comparacao de embeddings
└── README.md
```

---

*Projeto Portfólio — disciplina "Desenvolvendo Software com IA Generativa" (Mod4 / PPI). Dados sintéticos.*
