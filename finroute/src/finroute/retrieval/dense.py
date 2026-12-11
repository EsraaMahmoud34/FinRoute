"""Dense vector retriever backed by an embedder and vector store."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from typing import Any

from finroute.core.registry import register
from finroute.core.schemas import RetrievedItem, make_page_id

SUPPORTED_METRICS = ("cosine", "dot", "euclidean")


def normalize_metric(metric: str) -> str:
    """Normalize metric aliases ('cosine', 'dot', 'euclidean')."""
    key = metric.strip().lower()
    aliases = {
        "cos": "cosine",
        "cosine": "cosine",
        "dot": "dot",
        "dot_product": "dot",
        "ip": "dot",
        "euclid": "euclidean",
        "euclidean": "euclidean",
        "l2": "euclidean",
    }
    if key not in aliases:
        raise ValueError(
            f"Unsupported similarity metric {metric!r}. Expected one of: {SUPPORTED_METRICS}"
        )
    return aliases[key]
def _extract_dense_vector(item: Any) -> list[float]:
    """Normalize an embedder output item (EmbeddingResult, dict, array, or list) to list[float]."""
    if hasattr(item, "dense"):
        vec = item.dense
    elif isinstance(item, dict) and "dense" in item:
        vec = item["dense"]
    else:
        vec = item

    if hasattr(vec, "tolist"):
        vec = vec.tolist()

    if not isinstance(vec, Sequence) or isinstance(vec, (str, bytes)):
        raise TypeError(f"Unsupported embedding vector type: {type(vec).__name__}")

    result = [float(x) for x in vec]
    if not result:
        raise ValueError("Embedder returned an empty dense vector")
    return result


def compute_similarity(
    query_vec: Sequence[float],
    doc_vec: Sequence[float],
    *,
    metric: str = "cosine",
) -> tuple[float, float | None]:
    """Return (similarity_score, raw_distance) for two dense vectors.

    For cosine and dot, raw_distance is None and higher similarity is better.
    For euclidean, raw_distance is the L2 distance and similarity is
    1 / (1 + distance), so higher scores always mean closer matches.
    """
    if len(query_vec) != len(doc_vec):
        raise ValueError(f"Vector dimension mismatch: {len(query_vec)} != {len(doc_vec)}")
    norm_metric = normalize_metric(metric)

    if norm_metric == "dot":
        score = sum(float(a) * float(b) for a, b in zip(query_vec, doc_vec))
        return float(score), None
    if norm_metric == "cosine":
        dot_val = sum(float(a) * float(b) for a, b in zip(query_vec, doc_vec))
        q_norm = math.sqrt(sum(float(a) * float(a) for a in query_vec))
        d_norm = math.sqrt(sum(float(b) * float(b) for b in doc_vec))
        if q_norm == 0.0 or d_norm == 0.0:
            return 0.0, None
        return float(dot_val / (q_norm * d_norm)), None

    sq_diff = sum((float(a) - float(b)) ** 2 for a, b in zip(query_vec, doc_vec))
    dist = math.sqrt(sq_diff)
    return float(1.0 / (1.0 + dist)), float(dist)


def _matches_filters(payload: dict[str, Any], filters: dict[str, Any] | None) -> bool:
    if not filters:
        return True
    meta = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    for key, expected in filters.items():
        actual = payload.get(key, meta.get(key))
        if isinstance(expected, (list, tuple, set)):
            if actual not in expected:
                return False
        elif actual != expected:
            return False
    return True


def _build_retrieved_item(
    match: dict[str, Any],
    *,
    metric: str = "cosine",
    raw_distance_from_store: bool = False,
) -> RetrievedItem:
    """Convert a store match dict {'score', 'payload'} into a canonical RetrievedItem."""
    payload = dict(match.get("payload") or {})
    source = str(payload.get("source") or "")
    raw_pages = payload.get("page_numbers") or []
    page_numbers = [int(p) for p in raw_pages]

    raw_page_ids = payload.get("page_ids")
    if isinstance(raw_page_ids, list) and raw_page_ids:
        page_ids = [str(pid) for pid in raw_page_ids]
    elif source and page_numbers:
        page_ids = [make_page_id(source, p) for p in page_numbers]
    else:
        page_ids = []

    raw_metadata = payload.get("metadata")
    metadata = dict(raw_metadata) if isinstance(raw_metadata, dict) else {}
    for extra_key in ("title", "language", "char_start", "char_end", "section_hierarchy"):
        if extra_key in payload and payload[extra_key] is not None and extra_key not in metadata:
            metadata[extra_key] = payload[extra_key]

    raw_score = float(match.get("score", 0.0))
    raw_distance = match.get("raw_distance")
    if metric == "euclidean" and raw_distance is None and raw_distance_from_store:
        raw_distance = max(0.0, raw_score)
        score = 1.0 / (1.0 + raw_distance)
    else:
        score = raw_score

    metadata["metric"] = metric
    if raw_distance is not None:
        metadata["raw_distance"] = float(raw_distance)

    return RetrievedItem(
        chunk_id=str(payload.get("chunk_id") or ""),
        document_id=str(payload.get("document_id") or ""),
        score=float(score),
        source=source,
        page_numbers=page_numbers,
        page_ids=page_ids,
        original_text=str(payload.get("original_text") or payload.get("text") or ""),
        metadata=metadata,
    )


@register("retriever", "dense")
class DenseRetriever:
    """Semantic dense-vector retriever implementing BaseRetriever.

    Supports cosine, dot, and euclidean similarity metrics. Exact scoring can
    be used when requested explicitly or when the Qdrant collection metric
    differs from the requested metric.
    """

    metric: str = "cosine"

    def __init__(
        self,
        embedder: Any = None,
        store: Any = None,
        *,
        metric: str | None = None,
        scoring_mode: str = "auto",
        model_name: str = "BAAI/bge-m3",
        device: str | None = None,
        batch_size: int = 16,
        qdrant_url: str = "http://localhost:6333",
        collection: str = "finroute_chunks",
        qdrant_api_key: str | None = None,
        timeout_seconds: float = 120.0,
        score_threshold: float | None = None,
        default_limit: int = 5,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if default_limit < 1:
            raise ValueError("default_limit must be positive")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if scoring_mode not in {"auto", "store", "exact"}:
            raise ValueError("scoring_mode must be 'auto', 'store', or 'exact'")

        self.metric = normalize_metric(metric or type(self).metric)
        self.scoring_mode = scoring_mode

        if embedder is None:
            from finroute.embeddings.embeddings import Embedder

            embedder = Embedder(
                model_name=model_name,
                device=device,
                batch_size=batch_size,
                return_sparse=False,
                return_colbert=False,
            )

        if store is None:
            from finroute.stores.vector_store import QdrantChunkStore

            store = QdrantChunkStore(
                url=qdrant_url,
                collection=collection,
                api_key=qdrant_api_key,
                timeout_seconds=timeout_seconds,
            )

        self.embedder = embedder
        self.store = store
        self.score_threshold = score_threshold
        self.default_limit = default_limit

        # Exact-search caches. Call refresh_cache() after re-indexing data.
        self._cached_vectors: list[dict[str, Any]] | None = None
        self._cached_exact_records: list[dict[str, Any]] | None = None
        self._cached_exact_matrix: Any = None
        self._cached_exact_norms: Any = None

        # Cache the collection metric lookup in auto mode.
        self._collection_distance_checked = False
        self._cached_collection_distance: str | None = None

    @classmethod
    def from_config(
        cls,
        cfg: dict[str, Any],
        *,
        embedder: Any = None,
        store: Any = None,
    ) -> DenseRetriever:
        """Instantiate DenseRetriever from a resolved YAML/dict config."""
        emb_cfg = cfg.get("embedder", {}) if isinstance(cfg.get("embedder"), dict) else {}
        qdrant_cfg = cfg.get("qdrant", {}) if isinstance(cfg.get("qdrant"), dict) else {}
        ret_cfg = cfg.get("retrieval", {}) if isinstance(cfg.get("retrieval"), dict) else {}

        return cls(
            embedder=embedder,
            store=store,
            metric=ret_cfg.get("metric"),
            scoring_mode=str(ret_cfg.get("scoring_mode", "auto")),
            model_name=str(emb_cfg.get("model_name", "BAAI/bge-m3")),
            device=emb_cfg.get("device"),
            batch_size=int(emb_cfg.get("batch_size", 16)),
            qdrant_url=str(qdrant_cfg.get("url", "http://localhost:6333")),
            collection=str(qdrant_cfg.get("collection", "finroute_chunks")),
            qdrant_api_key=qdrant_cfg.get("api_key"),
            timeout_seconds=float(qdrant_cfg.get("timeout_seconds", 120.0)),
            score_threshold=ret_cfg.get("score_threshold"),
            default_limit=int(ret_cfg.get("top_k", ret_cfg.get("limit", 5))),
        )
        return False

        scroll_fn = getattr(self.store, "scroll_vectors", None)
        dist_fn = getattr(self.store, "collection_distance", None)
        if callable(dist_fn) and callable(scroll_fn):
            store_dist = self._get_collection_distance()
            if store_dist is not None and store_dist != self.metric:
                return True
        return False

    def refresh_cache(self) -> None:
        """Invalidate cached vectors and collection metric after store changes.

        Call this after re-indexing or changing the Qdrant collection configuration.
        """
        self._cached_vectors = None
        self._cached_exact_records = None
        self._cached_exact_matrix = None
        self._cached_exact_norms = None
        self._collection_distance_checked = False
        self._cached_collection_distance = None

    def _load_exact_vectors(self) -> list[dict[str, Any]]:
        if self._cached_vectors is None:
            scroll_fn = getattr(self.store, "scroll_vectors", None)
            if not callable(scroll_fn):
                raise RuntimeError(
                    f"Store {type(self.store).__name__} does not support scroll_vectors() "
                    f"for exact {self.metric} scoring"
                )
            self._cached_vectors = scroll_fn()
        return self._cached_vectors

    def _load_exact_matrix(self) -> tuple[list[dict[str, Any]], Any, Any]:
        """Build and cache a float32 matrix for vectorized exact scoring."""
        if self._cached_exact_matrix is not None:
            return (
                self._cached_exact_records or [],
                self._cached_exact_matrix,
                self._cached_exact_norms,
            )

        try:
            import numpy as np
        except ImportError:
            raise RuntimeError(
                "NumPy is required for vectorized exact scoring. Install it with: pip install numpy"
            ) from None

        records = self._load_exact_vectors()
        valid_records: list[dict[str, Any]] = []
        vectors: list[list[float]] = []
        expected_dim: int | None = None

        for record in records:
            raw_vector = record.get("vector")
            if raw_vector is None:
                continue
            vector = raw_vector.tolist() if hasattr(raw_vector, "tolist") else list(raw_vector)
            if not vector:
                continue

            if expected_dim is None:
                expected_dim = len(vector)
            elif len(vector) != expected_dim:
                raise ValueError(
                    "Stored vectors have inconsistent dimensions: "
                    f"expected {expected_dim}, found {len(vector)}"
                )

            valid_records.append(record)
            vectors.append([float(value) for value in vector])

        if not vectors:
            matrix = np.empty((0, 0), dtype=np.float32)
            norms = np.empty((0,), dtype=np.float32)
        else:
            matrix = np.asarray(vectors, dtype=np.float32)
            norms = np.linalg.norm(matrix, axis=1)

        self._cached_exact_records = valid_records
        self._cached_exact_matrix = matrix
        self._cached_exact_norms = norms
        return valid_records, matrix, norms
        return []

        query = np.asarray(vector, dtype=np.float32)
        if query.ndim != 1 or matrix.shape[1] != query.shape[0]:
            raise ValueError(
                "Query/stored vector dimension mismatch: "
                f"{query.shape[0] if query.ndim else 0} != {matrix.shape[1]}"
            )

        # Keep the existing payload-filter semantics before selecting top-k.
        candidate_indices = [
            index
            for index, record in enumerate(records)
            if _matches_filters(dict(record.get("payload") or {}), filters)
        ]
        if not candidate_indices:
            return []

        candidate_matrix = matrix[candidate_indices]
        if self.metric == "dot":
            scores = candidate_matrix @ query
            raw_distances = None
        elif self.metric == "cosine":
            dot_scores = candidate_matrix @ query
            query_norm = float(np.linalg.norm(query))
            denominators = doc_norms[candidate_indices] * query_norm
            scores = np.divide(
                dot_scores,
                denominators,
                out=np.zeros_like(dot_scores, dtype=np.float32),
                where=denominators != 0,
            )
            raw_distances = None
        else:
            distances = np.linalg.norm(candidate_matrix - query, axis=1)
            scores = 1.0 / (1.0 + distances)
            raw_distances = distances

        # Select only top-k first, then sort that small subset for final ranking.
        k = min(limit, len(candidate_indices))
        if len(candidate_indices) > k:
            top_positions = np.argpartition(scores, -k)[-k:]
        else:
            top_positions = np.arange(len(candidate_indices))
        top_positions = top_positions[np.argsort(scores[top_positions])[::-1]]

        results: list[dict[str, Any]] = []
        for position in top_positions:
            record_index = candidate_indices[int(position)]
            result: dict[str, Any] = {
                "score": float(scores[position]),
                "payload": dict(records[record_index].get("payload") or {}),
            }
            if raw_distances is not None:
                result["raw_distance"] = float(raw_distances[position])
            results.append(result)
        return results

    def _query_store(
        self,
        vector: list[float],
        *,
        limit: int,
        filters: dict[str, Any] | None,
        score_threshold: float | None,
    ) -> list[RetrievedItem]:
        use_exact = self._should_use_exact_scoring()
        if use_exact:
            matches = self._exact_search(vector, limit=limit, filters=filters)
            items = [
                _build_retrieved_item(
                    match, metric=self.metric, raw_distance_from_store=False
                )
                for match in matches
            ]
        else:
            if filters:
                matches = self.store.search(vector, limit=limit, filters=filters)
            else:
                matches = self.store.search(vector, limit=limit)
            items = [
                _build_retrieved_item(
                    match, metric=self.metric, raw_distance_from_store=True
                )
                for match in matches
            ]

        threshold = self.score_threshold if score_threshold is None else score_threshold
        if threshold is not None:
            items = [item for item in items if item.score >= threshold]
        items.sort(key=lambda item: item.score, reverse=True)
        return items
    
    def search_with_timing(
        self,
        query: str,
        *,
        limit: int | None = None,
        filters: dict[str, Any] | None = None,
        score_threshold: float | None = None,
    ) -> tuple[list[RetrievedItem], float, float]:
        """Search and return (items, embedding_time_ms, vector_search_time_ms)."""
        effective_limit = self.default_limit if limit is None else limit
        if effective_limit < 1:
            raise ValueError("limit must be positive")

        t0 = time.perf_counter()
        vector = self._encode_queries([query])[0]
        embed_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        items = self._query_store(
            vector,
            limit=effective_limit,
            filters=filters,
            score_threshold=score_threshold,
        )
        store_ms = (time.perf_counter() - t0) * 1000.0
        return items, embed_ms, store_ms

    def search(
        self,
        query: str,
        *,
        limit: int | None = None,
        filters: dict[str, Any] | None = None,
        score_threshold: float | None = None,
    ) -> list[RetrievedItem]:
        """Retrieve top-k chunks by dense similarity."""
        items, _, _ = self.search_with_timing(
            query,
            limit=limit,
            filters=filters,
            score_threshold=score_threshold,
        )
        return items

    def search_batch(
        self,
        queries: list[str],
        *,
        limit: int | None = None,
        filters: dict[str, Any] | None = None,
        score_threshold: float | None = None,
    ) -> list[list[RetrievedItem]]:
        """Batch-encode queries and retrieve top-k results for each query."""
        effective_limit = self.default_limit if limit is None else limit
        if effective_limit < 1:
            raise ValueError("limit must be positive")
        if not queries:
            return []

        vectors = self._encode_queries(queries)
        return [
            self._query_store(
                vector,
                limit=effective_limit,
                filters=filters,
                score_threshold=score_threshold,
            )
            for vector in vectors
        ]
