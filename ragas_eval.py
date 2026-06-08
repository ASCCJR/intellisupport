"""RAGAS no corpus do IntelliSupport — golden set de 10 perguntas industriais.

Judge: Groq llama-3.1-8b-instant (LLM) + Gemini (embeddings). Serial p/ respeitar rate limit.
Metricas: faithfulness, answer_relevancy, context_precision.
Uso: python ragas_eval.py
"""

import os
import sys

sys.path.insert(0, ".")

from dotenv import load_dotenv

load_dotenv()

from datasets import Dataset
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import answer_relevancy, context_precision, faithfulness
from ragas.run_config import RunConfig

from src.pipeline.rag import build_rag_pipeline

GOLDEN = [
    {"q": "O que significa o codigo F002 no inversor?",
     "gt": "Sobretensao no barramento CC, geralmente por desaceleracao rapida; aumentar o tempo de desaceleracao (P004) resolve."},
    {"q": "Como identificar cavitacao numa bomba centrifuga?",
     "gt": "Ruido de cascalho, vibracao e queda de vazao; causada por NPSH baixo ou succao obstruida."},
    {"q": "Quais as causas de superaquecimento no motor eletrico?",
     "gt": "Sobrecarga, ventilacao obstruida, desbalanceamento de fases ou rolamento travando."},
    {"q": "O que significa o codigo F007 no inversor e o que fazer?",
     "gt": "Curto-circuito de saida; nao religar e medir o isolamento do motor e cabos antes."},
    {"q": "Por que o compressor esta consumindo muito oleo?",
     "gt": "Elemento separador de oleo saturado ou rompido; trocar o separador e limpar o retorno."},
    {"q": "Qual o procedimento de bloqueio de seguranca antes da manutencao?",
     "gt": "LOTO: desligar, isolar a fonte de energia, aplicar cadeado e etiqueta, dissipar energia residual e testar."},
    {"q": "Qual a faixa de vibracao aceitavel para o motor?",
     "gt": "Ate cerca de 2.8 mm/s RMS (ISO 10816); acima disso investigar alinhamento e rolamento."},
    {"q": "Como resolver o codigo F002 que aparece ao parar a esteira?",
     "gt": "Aumentar o tempo de desaceleracao (P004) ou instalar resistor de frenagem."},
    {"q": "Com que frequencia trocar o oleo do compressor de parafuso?",
     "gt": "A cada 2000 horas de operacao."},
    {"q": "A bomba gira mas nao recalca, o que verificar?",
     "gt": "Perda de escorva (entrada de ar na succao) ou rotor obstruido; reescorvar e desobstruir."},
]


def main() -> None:
    print(f"Construindo pipeline + respostas para {len(GOLDEN)} queries...")
    pipeline = build_rag_pipeline()
    records = []
    for i, item in enumerate(GOLDEN, 1):
        out = pipeline.answer(item["q"], k=5)
        hits = pipeline.retrieve(item["q"], k=5)
        records.append({
            "user_input": item["q"],
            "response": out["answer"],
            "retrieved_contexts": [h["text"] for h in hits],
            "reference": item["gt"],
        })
        print(f"  {i}/{len(GOLDEN)} respondida")

    ds = Dataset.from_list(records)

    judge_llm = LangchainLLMWrapper(
        ChatGroq(model="llama-3.1-8b-instant", temperature=0.0, max_tokens=4096)
    )
    judge_embed = LangchainEmbeddingsWrapper(
        GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001",
                                     google_api_key=os.environ["GEMINI_API_KEY"])
    )
    rc = RunConfig(max_workers=1, timeout=600, max_wait=120, max_retries=15)

    print("\nRodando RAGAS (serial, ~8-10 min)...")
    result = evaluate(
        ds, metrics=[faithfulness, answer_relevancy, context_precision],
        llm=judge_llm, embeddings=judge_embed, run_config=rc,
    )
    df = result.to_pandas()
    m = df[["faithfulness", "answer_relevancy", "context_precision"]].mean()
    df.to_csv("ragas_intellisupport.csv", index=False)

    print("\n==================== RESULTADO RAGAS ====================")
    print(df[["user_input", "faithfulness", "answer_relevancy", "context_precision"]].to_string(index=False))
    print("\n>>> PARA O FORM:")
    print(f"faithfulness={m['faithfulness']:.2f}, answer_relevancy={m['answer_relevancy']:.2f}, context_precision={m['context_precision']:.2f}")


if __name__ == "__main__":
    main()
