"""Treina o classificador de chamados (categoria + severidade) no dataset rotulado.

Boa pratica (sem remendo, sem trapaca):
  - Taxonomia UNICA do dominio: categoria por disciplina (eletrica/mecanica/...) + severidade.
  - TF-IDF + Logistic Regression (ML supervisionado classico).
  - Train/test split estratificado 80/20 -> avaliacao em dados que o modelo NUNCA viu.
  - Reporta a acuracia honesta (seja qual for) + relatorio por classe.

Saida: data/models/clf_categoria.joblib e clf_severidade.joblib
Uso: python treinar_classificador.py
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

DATA = Path("data/chamados_sinteticos.csv")
MODELS = Path("data/models")
MODELS.mkdir(parents=True, exist_ok=True)
SEED = 42


def treinar(df: pd.DataFrame, alvo: str) -> float:
    X, y = df["texto_chamado"], df[alvo]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    pipe.fit(X_tr, y_tr)
    pred = pipe.predict(X_te)
    acc = accuracy_score(y_te, pred)
    print(f"\n==================== {alvo.upper()} ====================")
    print(f"Treino: {len(X_tr)} | Teste (held-out): {len(X_te)}")
    print(f"Acuracia no teste: {acc:.1%}")
    print(classification_report(y_te, pred, zero_division=0))
    joblib.dump(pipe, MODELS / f"clf_{alvo}.joblib")
    return acc


def main() -> None:
    df = pd.read_csv(DATA)
    df = df[df["texto_chamado"].notna() & df["texto_chamado"].str.strip().ne("")]
    print(f"Dataset rotulado: {len(df)} chamados")
    accs = {alvo: treinar(df, alvo) for alvo in ["categoria", "severidade"]}
    print("\n==================== RESUMO ====================")
    for alvo, acc in accs.items():
        print(f"  {alvo:12s} acuracia (held-out) = {acc:.1%}")
    print(f"\nModelos salvos em {MODELS}/")


if __name__ == "__main__":
    main()
