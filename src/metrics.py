"""Бинарная релевантность. Пустая цель даёт 0 и отдельно учитывается в знаменателе."""
from math import log2, fsum


def _top(predicted, k):
    if k <= 0:
        raise ValueError("k должно быть положительным")
    top = predicted[:k]
    if len(top) != len(set(top)):
        raise ValueError("Повтор объявления в выдаче")
    return top


def recall_at_k(relevant, predicted, k=100):
    targets = set(relevant)
    top = _top(predicted, k)
    return len(targets.intersection(top)) / len(targets) if targets else 0.0


def ndcg_at_k(relevant, predicted, k=10):
    targets = set(relevant)
    top = _top(predicted, k)
    if not targets:
        return 0.0
    dcg = fsum(1 / log2(rank + 1) for rank, item in enumerate(top, 1) if item in targets)
    ideal = fsum(1 / log2(rank + 1) for rank in range(1, min(k, len(targets)) + 1))
    return dcg / ideal
