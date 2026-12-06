from __future__ import annotations

import json
import time
from pathlib import Path

import faiss
import numpy as np
from sklearn.decomposition import PCA

from similarity.config import Settings
from similarity.embeddings import hash_product_ids


def build_exact_index(vectors: np.ndarray) -> faiss.IndexFlatIP:
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def build_hnsw_index(
    vectors: np.ndarray, neighbours_per_node: int, construction_depth: int, search_depth: int
) -> faiss.IndexHNSWFlat:
    index = faiss.IndexHNSWFlat(vectors.shape[1], neighbours_per_node, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = construction_depth
    index.add(vectors)
    index.hnsw.efSearch = search_depth
    return index


def set_search_depth(index: faiss.IndexHNSWFlat, search_depth: int) -> None:
    index.hnsw.efSearch = search_depth


def search_index(index: faiss.Index, queries: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
    return index.search(queries, top_k)


def drop_self_matches(ids: np.ndarray, query_positions: np.ndarray, top_k: int) -> np.ndarray:
    cleaned = np.empty((len(ids), top_k), dtype=ids.dtype)
    for row, query in enumerate(query_positions):
        kept = ids[row][ids[row] != query]
        cleaned[row] = kept[:top_k]
    return cleaned


def compute_overlap_recall(approximate_ids: np.ndarray, exact_ids: np.ndarray) -> float:
    shared = [len(set(a) & set(e)) for a, e in zip(approximate_ids, exact_ids)]
    return float(np.sum(shared) / exact_ids.size)


def compute_tie_aware_recall(
    approximate_ids: np.ndarray, query_positions: np.ndarray, vectors: np.ndarray, exact_ids: np.ndarray, tolerance: float = 1e-5
) -> float:
    hits = 0
    for approximate, query, exact in zip(approximate_ids, query_positions, exact_ids):
        query_vector = vectors[query]
        threshold = float((vectors[exact] @ query_vector).min()) - tolerance
        hits += int(((vectors[approximate] @ query_vector) >= threshold).sum())
    return float(hits / approximate_ids.size)


def measure_single_query_latency_ms(index: faiss.Index, queries: np.ndarray, top_k: int) -> tuple[float, float]:
    durations = []
    for row in range(len(queries)):
        started = time.perf_counter()
        index.search(queries[row:row + 1], top_k)
        durations.append(1000 * (time.perf_counter() - started))
    return float(np.percentile(durations, 50)), float(np.percentile(durations, 95))


def measure_index_size_mb(index: faiss.Index) -> float:
    return len(faiss.serialize_index(index)) / 1e6


def fit_pca_projection(vectors: np.ndarray, components: int, whiten: bool = False, seed: int = 0) -> PCA:
    return PCA(n_components=components, whiten=whiten, random_state=seed).fit(vectors)


def apply_pca_projection(projection: PCA, vectors: np.ndarray) -> np.ndarray:
    reduced = projection.transform(vectors).astype(np.float32)
    norms = np.linalg.norm(reduced, axis=1, keepdims=True)
    return reduced / np.where(norms == 0, 1.0, norms)


def save_index(index: faiss.Index, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(path))


def load_index(path: Path) -> faiss.Index:
    return faiss.read_index(str(path))


def build_hnsw_metadata(product_id_hash: str, vectors: np.ndarray, settings: Settings) -> dict:
    return {
        "product_id_hash": product_id_hash,
        "rows": int(vectors.shape[0]),
        "dimensions": int(vectors.shape[1]),
        "neighbours_per_node": settings.hnsw_neighbours_per_node,
        "construction_depth": settings.hnsw_construction_depth,
        "text_model_name": settings.text_model_name,
    }


def save_hnsw_artifacts(index: faiss.Index, metadata: dict, settings: Settings) -> tuple[Path, Path]:
    index_path = settings.artifacts_dir / settings.hnsw_index_file
    metadata_path = settings.artifacts_dir / settings.hnsw_metadata_file
    save_index(index, index_path)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return index_path, metadata_path


def load_hnsw_index_if_current(product_ids, settings: Settings) -> faiss.Index | None:
    index_path = settings.artifacts_dir / settings.hnsw_index_file
    metadata_path = settings.artifacts_dir / settings.hnsw_metadata_file
    if not index_path.exists() or not metadata_path.exists():
        return None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    current = (
        metadata["product_id_hash"] == hash_product_ids(product_ids)
        and metadata["neighbours_per_node"] == settings.hnsw_neighbours_per_node
        and metadata["construction_depth"] == settings.hnsw_construction_depth
        and metadata["text_model_name"] == settings.text_model_name
    )
    if not current:
        return None
    index = load_index(index_path)
    index.hnsw.efSearch = settings.hnsw_search_depth
    return index


def build_search_hnsw_index(vectors: np.ndarray, settings: Settings) -> faiss.Index:
    return build_hnsw_index(
        np.ascontiguousarray(vectors, dtype=np.float32),
        settings.hnsw_neighbours_per_node,
        settings.hnsw_construction_depth,
        settings.hnsw_search_depth,
    )
