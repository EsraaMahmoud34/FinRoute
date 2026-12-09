"""Euclidean-distance (L2) dense retriever."""

from __future__ import annotations

from finroute.core.registry import register
from finroute.retrieval.dense import DenseRetriever as _BaseDenseRetriever

METRIC = "euclidean"


@register("retriever", "dense_euclidean")
class EuclideanDenseRetriever(_BaseDenseRetriever):
    """Dense retriever using Euclidean (L2) distance converted to ``1 / (1 + d)`` similarity."""

    metric: str = METRIC

    def __init__(self, *args, **kwargs) -> None:
        kwargs.setdefault("metric", METRIC)
        super().__init__(*args, **kwargs)


# Uniform symbol exported for path-based swapping via load_retriever_from_path()
DenseRetriever = EuclideanDenseRetriever
