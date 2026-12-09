"""FinRoute retrieval specialists, metric variants, fusion, and rerankers."""

from finroute.retrieval.bm25_retriever import BM25Retriever, payload_to_retrieved_item
from finroute.retrieval.cosine.dense import CosineDenseRetriever
from finroute.retrieval.dense import DenseRetriever
from finroute.retrieval.dot.dense import DotDenseRetriever
from finroute.retrieval.euclidean.dense import EuclideanDenseRetriever
from finroute.retrieval.fusion import (
    compute_overlap,
    compute_score_margin,
    reciprocal_rank_fusion,
)
from finroute.retrieval.hybrid_retriever import HybridRetriever
from finroute.retrieval.loader import (
    load_retriever_class_from_path,
    load_retriever_from_path,
    resolve_retriever_path,
)
from finroute.retrieval.service import RetrievalEngine

__all__ = [
    "BM25Retriever",
    "CosineDenseRetriever",
    "DenseRetriever",
    "DotDenseRetriever",
    "EuclideanDenseRetriever",
    "HybridRetriever",
    "RetrievalEngine",
    "compute_overlap",
    "compute_score_margin",
    "load_retriever_class_from_path",
    "load_retriever_from_path",
    "payload_to_retrieved_item",
    "reciprocal_rank_fusion",
    "resolve_retriever_path",
]
