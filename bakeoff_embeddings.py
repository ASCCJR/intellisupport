"""Bake-off de embeddings para o corpus do IntelliSupport.

Compara, no MESMO corpus e nas MESMAS queries PT-BR, modelos de embedding:
  - local:   paraphrase-multilingual-MiniLM-L12-v2 (sentence-transformers)
  - hospedado: gemini-embedding-001 (precisa GEMINI_API_KEY no .env)

Metrica justa entre modelos diferentes: para cada query existe 1 documento-alvo
esperado; medimos se ele aparece no top-3 (hit) e em que posicao (rank).
Distancia e reportada so como sinal secundario (escala difere entre modelos).

Uso: python bakeoff_embeddings.py
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

import chromadb

load_dotenv()

CORPUS_DIR = Path("data/corpus")

# (pergunta, substring do arquivo-alvo esperado)
QUERIES = [
    ("O que significa o codigo de falha F002 no inversor?", "inversor"),
    ("Como identificar cavitacao em uma bomba centrifuga?", "bomba"),
    ("Qual a causa provavel de superaquecimento no motor eletrico?", "motor"),
    ("Com que frequencia trocar o oleo do compressor de parafuso?", "compressor"),
    ("Como fazer o bloqueio de seguranca (LOTO) antes da manutencao?", "seguranca"),
    ("Qual a faixa de vibracao aceitavel para o motor?", "parametros"),
    ("Ja houve chamado de oleo aparecendo na linha de ar comprimido?", "historico"),
]


def carregar_chunks() -> tuple[list[str], list[dict], list[str]]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800, chunk_overlap=100, separators=["\n\n", "\n", ". ", " ", ""]
    )
    ids, docs, metas = [], [], []
    for pdf in sorted(CORPUS_DIR.glob("*.pdf")):
        reader = PdfReader(pdf)
        for pi, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            for ci, chunk in enumerate(splitter.split_text(text)):
                ids.append(f"{pdf.name}-p{pi}-c{ci}")
                docs.append(chunk)
                metas.append({"source": pdf.name})
    return ids, metas, docs


def avaliar(nome_modelo: str, embed_fn) -> dict:
    import uuid
    client = chromadb.EphemeralClient()
    col = client.get_or_create_collection(name=f"bake_{uuid.uuid4().hex[:8]}", embedding_function=embed_fn)
    ids, metas, docs = carregar_chunks()
    for s in range(0, len(ids), 50):
        col.add(ids=ids[s:s + 50], documents=docs[s:s + 50], metadatas=metas[s:s + 50])
        time.sleep(0.3)  # respeita rate limit do provider hospedado

    print(f"\n=== {nome_modelo}  ({col.count()} chunks indexados) ===")
    hits, ranks = 0, []
    for q, alvo in QUERIES:
        r = col.query(query_texts=[q], n_results=5)
        fontes = [m["source"] for m in r["metadatas"][0]]
        dists = r["distances"][0]
        rank = next((i + 1 for i, f in enumerate(fontes[:3]) if alvo in f), 0)
        if rank:
            hits += 1
            ranks.append(rank)
        status = f"top-{rank}" if rank else "MISS"
        print(f"  [{status:6s}] dist1={dists[0]:.3f} | alvo='{alvo}' | top3={[f.split('-')[0][:14] for f in fontes[:3]]}")
    mean_rank = sum(ranks) / len(ranks) if ranks else 0
    print(f"  --> hit@3 = {hits}/{len(QUERIES)}  | rank medio (quando acerta) = {mean_rank:.2f}")
    return {"modelo": nome_modelo, "hit@3": f"{hits}/{len(QUERIES)}", "rank_medio": round(mean_rank, 2)}


def main() -> None:
    resultados = []

    # 1) Local multilingue
    from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
    _hub = Path.home() / ".cache/huggingface/hub/models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2/snapshots"
    if _hub.exists() and (any(_hub.glob("*/*.safetensors")) or any(_hub.glob("*/pytorch_model.bin"))):
        os.environ["HF_HUB_OFFLINE"] = "1"
    local_fn = SentenceTransformerEmbeddingFunction(model_name="paraphrase-multilingual-MiniLM-L12-v2")
    resultados.append(avaliar("LOCAL paraphrase-multilingual-MiniLM-L12-v2", local_fn))

    # 2) Gemini hospedado (se tiver key)
    if os.environ.get("GEMINI_API_KEY"):
        os.environ.pop("HF_HUB_OFFLINE", None)  # nao afeta a API, mas evita confusao
        from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
        try:
            gem_fn = OpenAIEmbeddingFunction(
                api_key=os.environ["GEMINI_API_KEY"],
                model_name="gemini-embedding-001",
                api_base="https://generativelanguage.googleapis.com/v1beta/openai/",
            )
            resultados.append(avaliar("HOSPEDADO gemini-embedding-001", gem_fn))
        except Exception as e:
            print(f"\n[Gemini] falhou: {e}")
    else:
        print("\n[Gemini] GEMINI_API_KEY nao encontrada no .env -> pulando o hospedado.")

    print("\n" + "=" * 60)
    print("RESUMO (maior hit@3 e menor rank medio = melhor)")
    for r in resultados:
        print(f"  {r['modelo']:48s} hit@3={r['hit@3']}  rank_medio={r['rank_medio']}")


if __name__ == "__main__":
    main()
