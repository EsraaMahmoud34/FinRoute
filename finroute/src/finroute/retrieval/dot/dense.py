"""Dot-product dense retriever."""

from __future__ import annotations

from finroute.core.registry import register
from finroute.retrieval.dense import DenseRetriever as _BaseDenseRetriever

METRIC = "dot"


@register("retriever", "dense_dot")
class DotDenseRetriever(_BaseDenseRetriever):
    """Dense retriever using inner/dot product similarity."""

    metric: str = METRIC

    def __init__(self, *args, **kwargs) -> None:
        kwargs.setdefault("metric", METRIC)
        super().__init__(*args, **kwargs)


# Uniform symbol exported for path-based swapping via load_retriever_from_path()
DenseRetriever = DotDenseRetriever
