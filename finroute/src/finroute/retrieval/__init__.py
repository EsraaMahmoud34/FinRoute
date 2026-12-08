"""FinRoute retrieval specialists, metric variants, fusion, and rerankers."""

from finroute.retrieval.cosine.dense import CosineDenseRetriever
from finroute.retrieval.dense import DenseRetriever
from finroute.retrieval.dot.dense import DotDenseRetriever
from finroute.retrieval.euclidean.dense import EuclideanDenseRetriever
from finroute.retrieval.loader import (
    load_retriever_class_from_path,
    load_retriever_from_path,
    resolve_retriever_path,
)

__all__ = [
    "CosineDenseRetriever",
    "DenseRetriever",
    "DotDenseRetriever",
    "EuclideanDenseRetriever",
    "load_retriever_class_from_path",
    "load_retriever_from_path",
    "resolve_retriever_path",
]
