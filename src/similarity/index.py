from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from similarity.config import Settings, get_settings
from similarity.embeddings import fingerprint_product_order


def build_text_index(vectors: np.ndarray, settings: Settings | None = None):
    import faiss

    settings = settings or get_settings()
    index = faiss.IndexHNSWFlat(vectors.shape[1], settings.hnsw_links_per_node, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = settings.hnsw_build_search_width
    index.add(np.ascontiguousarray(vectors, dtype=np.float32))
    index.hnsw.efSearch = settings.hnsw_query_search_width
    return index


def describe_index(products: pd.DataFrame, vectors: np.ndarray, settings: Settings) -> dict:
    return {
        "text_model_name": settings.text_model_name,
        "rows": int(vectors.shape[0]),
        "dimensions": int(vectors.shape[1]),
        "links_per_node": settings.hnsw_links_per_node,
        "build_search_width": settings.hnsw_build_search_width,
        "product_order_fingerprint": fingerprint_product_order(products["product_id"]),
    }


def index_path(settings: Settings) -> Path:
    return settings.artifacts_dir / settings.text_index_file


def index_description_path(settings: Settings) -> Path:
    return settings.artifacts_dir / settings.text_index_description_file


def save_text_index(index, description: dict, settings: Settings | None = None) -> Path:
    import faiss

    settings = settings or get_settings()
    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    temporary_path = index_path(settings).with_name(index_path(settings).name + ".partial")
    faiss.write_index(index, str(temporary_path))
    os.replace(temporary_path, index_path(settings))
    index_description_path(settings).write_text(json.dumps(description, indent=2), encoding="utf-8")
    return index_path(settings)


def find_index_mismatches(products: pd.DataFrame, description: dict, settings: Settings) -> list[str]:
    mismatches = []
    if description["rows"] != len(products):
        mismatches.append(f"index holds {description['rows']} products, table has {len(products)}")
    if description["product_order_fingerprint"] != fingerprint_product_order(products["product_id"]):
        mismatches.append("the products are not in the order the index was built for")
    if description["text_model_name"] != settings.text_model_name:
        mismatches.append(f"built from {description['text_model_name']} vectors but settings use {settings.text_model_name}")
    if (description["links_per_node"], description["build_search_width"]) != (settings.hnsw_links_per_node, settings.hnsw_build_search_width):
        mismatches.append("built with different HNSW settings")
    return mismatches


def load_text_index(products: pd.DataFrame, settings: Settings | None = None):
    import faiss

    settings = settings or get_settings()
    if not index_path(settings).exists():
        raise FileNotFoundError(f"No search index at {index_path(settings)}. Run scripts/build_artifacts.py first.")
    description = json.loads(index_description_path(settings).read_text(encoding="utf-8"))
    mismatches = find_index_mismatches(products, description, settings)
    if mismatches:
        raise ValueError("Search index does not match the products: " + "; ".join(mismatches))
    index = faiss.read_index(str(index_path(settings)))
    index.hnsw.efSearch = settings.hnsw_query_search_width
    return index


def nearest_rows(index, query_vector: np.ndarray, count: int) -> np.ndarray:
    import faiss

    search_width = faiss.SearchParametersHNSW(efSearch=max(index.hnsw.efSearch, count))
    _, rows = index.search(np.ascontiguousarray(query_vector.reshape(1, -1), dtype=np.float32), count, params=search_width)
    return rows[0][rows[0] >= 0]
