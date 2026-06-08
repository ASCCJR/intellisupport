"""RAG pipeline — chunk, embed, index, retrieve, generate (IntelliSupport).

Stack: GERACAO via Groq (OpenAI-compatible) + EMBEDDINGS via Gemini.
Groq nao expoe endpoint de embeddings, entao decouplamos: cliente LLM != embed_fn.
Reaproveita as funcoes do notebook 02. TODOs 1-3 preenchidos.
"""

from __future__ import annotations

import os
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
from pypdf import PdfReader

from src.pipeline.routing import route

GROQ_BASE = "https://api.groq.com/openai/v1"
GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/openai/"


def make_llm_client() -> OpenAI:
    """Cliente de GERACAO: Groq (OpenAI-compatible)."""
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise RuntimeError("Configure GROQ_API_KEY no .env (geracao via Groq).")
    return OpenAI(api_key=key, base_url=GROQ_BASE)


def make_embed_fn() -> OpenAIEmbeddingFunction:
    """Funcao de EMBEDDING: Gemini (escolhido no bake-off: melhor PT-BR + deploy leve)."""
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("Configure GEMINI_API_KEY no .env (embeddings via Gemini).")
    return OpenAIEmbeddingFunction(
        api_key=key,
        model_name=os.environ.get("EMBED_MODEL", "gemini-embedding-001"),
        api_base=GEMINI_BASE,
    )


class RAGPipeline:
    """Pipeline RAG end-to-end com Chroma local (geracao Groq, embeddings Gemini)."""

    def __init__(
        self,
        corpus_dir: str = "data/corpus",
        persist_dir: str = "data/chroma",
        collection_name: str = "kb_intellisupport",
        llm_model: str | None = None,
    ) -> None:
        self.client = make_llm_client()
        self.llm_model = llm_model or os.environ.get("LLM_MODEL", "llama-3.1-8b-instant")
        self.embed_fn = make_embed_fn()
        self.corpus_dir = Path(corpus_dir)
        self.persist_dir = persist_dir
        self.collection_name = collection_name

        chroma = chromadb.PersistentClient(path=persist_dir)
        self.collection = chroma.get_or_create_collection(
            name=collection_name, embedding_function=self.embed_fn
        )

    # ------------------------------------------------------------------ TODO 1
    def ingest_and_index(self) -> int:
        """Le PDFs de `corpus_dir`, faz chunking 800/100 e indexa em Chroma."""
        # TODO 1.A — ingestao dos PDFs (notebook 02, Etapa 1)
        docs: list[dict] = []
        for pdf_path in sorted(self.corpus_dir.glob("*.pdf")):
            reader = PdfReader(pdf_path)
            for page_idx, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                if text.strip():
                    docs.append({"text": text, "source": pdf_path.name, "page": page_idx + 1})

        # TODO 1.B — chunking recursivo 800/100 (notebook 02, Etapa 2)
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800, chunk_overlap=100, separators=["\n\n", "\n", ". ", " ", ""]
        )
        chunks: list[dict] = []
        for doc in docs:
            for i, ch in enumerate(splitter.split_text(doc["text"])):
                chunks.append({
                    "id": f"{doc['source']}-p{doc['page']}-c{i}",
                    "text": ch, "source": doc["source"], "page": doc["page"],
                })

        # TODO 1.C — indexar em lotes (respeita rate limit do embedding hospedado)
        for s in range(0, len(chunks), 50):
            lote = chunks[s:s + 50]
            self.collection.add(
                ids=[c["id"] for c in lote],
                documents=[c["text"] for c in lote],
                metadatas=[{"source": c["source"], "page": c["page"]} for c in lote],
            )
        return self.collection.count()

    # ------------------------------------------------------------------ TODO 2
    def retrieve(self, query: str, k: int = 5) -> list[dict]:
        """Busca top-k chunks similares a query (notebook 02, Etapa 4)."""
        result = self.collection.query(query_texts=[query], n_results=k)
        return [
            {
                "text": result["documents"][0][i],
                "source": result["metadatas"][0][i]["source"],
                "page": result["metadatas"][0][i]["page"],
                "distance": result["distances"][0][i],
            }
            for i in range(len(result["documents"][0]))
        ]

    # ------------------------------------------------------------------ TODO 3
    def answer(self, question: str, k: int = 5) -> dict:
        """RAG completo: retrieve -> routing por confianca -> augment -> generate.

        Retorna {answer, sources, confidence, model_used, routing_reason}.
        """
        hits = self.retrieve(question, k=k)
        top_distance = hits[0]["distance"] if hits else 1.0
        # Indice de confianca: distancia menor = mais confiavel. Vira sinal de routing.
        confidence = round(max(0.0, 1.0 - top_distance), 3)
        decision = route(question, top_distance=top_distance)

        context = "\n\n---\n\n".join(f"[{h['source']}:p{h['page']}]\n{h['text']}" for h in hits)
        resp = self.client.chat.completions.create(
            model=decision.model,
            messages=[{"role": "user", "content": PROMPT_TEMPLATE.format(context=context, question=question)}],
            temperature=0.0,
        )
        return {
            "answer": resp.choices[0].message.content or "",
            "sources": [(h["source"], h["page"]) for h in hits],
            "confidence": confidence,
            "model_used": decision.model,
            "routing_reason": decision.reason,
        }


PROMPT_TEMPLATE = """Voce e o IntelliSupport, assistente de suporte tecnico para manutencao industrial.
Responda a duvida do tecnico/operador APENAS com base no contexto abaixo (manuais, procedimentos
de diagnostico e historico de chamados). Seja direto e pratico.
Se a informacao nao estiver no contexto, diga "Nao encontrado na base de conhecimento" e sugira
abrir um chamado. Sempre cite a fonte no formato [arquivo:pagina].

CONTEXTO:
{context}

PERGUNTA: {question}

RESPOSTA:"""


def build_rag_pipeline(corpus_dir: str = "data/corpus") -> RAGPipeline:
    """Factory: cria pipeline e indexa o corpus se ainda nao indexado."""
    pipeline = RAGPipeline(corpus_dir=corpus_dir)
    if pipeline.collection.count() == 0:
        pipeline.ingest_and_index()
    return pipeline
