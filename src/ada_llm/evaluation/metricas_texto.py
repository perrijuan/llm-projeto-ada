"""Métricas de texto sem dependências externas: ROUGE-1/2/L, Token-F1 e Exact Match.

A tokenização usa `\\w+` em Unicode, então acentos do português, espanhol e
francês são preservados (o tokenizador padrão do rouge_score descarta tudo que
não é a-z0-9). ROUGE-L é a F1 da maior subsequência comum (LCS) em nível de
sentença, como no `rougeL` do rouge_score.
"""
from __future__ import annotations

from collections import Counter
import re
import unicodedata

_TOKEN = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str | None) -> list[str]:
    normalized = unicodedata.normalize("NFC", text or "").lower()
    return _TOKEN.findall(normalized)


def _f1(overlap: int, pred_total: int, ref_total: int) -> float:
    if overlap == 0 or pred_total == 0 or ref_total == 0:
        return 0.0
    precision, recall = overlap / pred_total, overlap / ref_total
    return 2 * precision * recall / (precision + recall)


def _ngrams(tokens: list[str], n: int) -> Counter:
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def rouge_n(prediction: str, reference: str, n: int) -> float:
    pred, ref = _ngrams(tokenize(prediction), n), _ngrams(tokenize(reference), n)
    return _f1(sum((pred & ref).values()), sum(pred.values()), sum(ref.values()))


def lcs_length(a: list[str], b: list[str]) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = [0] * (len(b) + 1)
    for token_a in a:
        current = [0]
        for j, token_b in enumerate(b, start=1):
            current.append(previous[j - 1] + 1 if token_a == token_b else max(previous[j], current[j - 1]))
        previous = current
    return previous[-1]


def rouge_l(prediction: str, reference: str) -> float:
    pred, ref = tokenize(prediction), tokenize(reference)
    return _f1(lcs_length(pred, ref), len(pred), len(ref))


def token_f1(prediction: str, reference: str) -> float:
    pred, ref = Counter(tokenize(prediction)), Counter(tokenize(reference))
    return _f1(sum((pred & ref).values()), sum(pred.values()), sum(ref.values()))


def exact_match(prediction: str, reference: str) -> float:
    """Igualdade após normalização; num dataset de exame equivale à accuracy."""
    return float(tokenize(prediction) == tokenize(reference))


METRICS = {
    "rouge_1": lambda p, r: rouge_n(p, r, 1),
    "rouge_2": lambda p, r: rouge_n(p, r, 2),
    "rouge_l": rouge_l,
    "token_f1": token_f1,
    "exact_match": exact_match,
}


def score_pairs(predictions: list[str], references: list[str]) -> dict[str, float]:
    """Média de cada métrica sobre os pares (predição, referência)."""
    if len(predictions) != len(references) or not predictions:
        raise ValueError("Predições e referências precisam ter o mesmo tamanho, maior que zero.")
    return {name: sum(fn(p, r) for p, r in zip(predictions, references)) / len(predictions)
            for name, fn in METRICS.items()}
