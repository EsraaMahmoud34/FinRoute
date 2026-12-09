"""FinRoute evaluation metrics, profiling, run tracking, and comparison exports."""

from finroute.evaluation.compare_retrievers import (
    evaluate_retrievers,
    export_comparison_excel,
    load_benchmark_queries,
)
from finroute.evaluation.metrics import (
    aggregate_metrics,
    completeness_at_k,
    evaluate_query_results,
    mrr,
    ndcg_at_k,
    recall_at_k,
    score_stats,
)
from finroute.evaluation.profiler import QueryProfile, profile_query, summarize_profiles
from finroute.evaluation.tracker import RunTracker

__all__ = [
    "QueryProfile",
    "RunTracker",
    "aggregate_metrics",
    "completeness_at_k",
    "evaluate_query_results",
    "evaluate_retrievers",
    "export_comparison_excel",
    "load_benchmark_queries",
    "mrr",
    "ndcg_at_k",
    "profile_query",
    "recall_at_k",
    "score_stats",
    "summarize_profiles",
]
