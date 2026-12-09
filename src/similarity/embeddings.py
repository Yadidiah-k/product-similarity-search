from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from similarity.config import Settings, get_settings


def load_text_model(model_name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def embed_texts(texts: list[str], model, batch_size: int) -> np.ndarray:
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )
    return vectors.astype(np.float32)


def fingerprint_product_order(product_ids: pd.Series) -> str:
    joined_ids = "|".join(product_ids.astype(str))
    return hashlib.sha256(joined_ids.encode("utf-8")).hexdigest()[:16]


def describe_embeddings(products: pd.DataFrame, vectors: np.ndarray, settings: Settings) -> dict:
    return {
        "model_name": settings.text_model_name,
        "text_column": settings.embedding_text_column,
        "rows": int(vectors.shape[0]),
        "dimensions": int(vectors.shape[1]),
        "product_order_fingerprint": fingerprint_product_order(products["product_id"]),
    }


def embed_products(products: pd.DataFrame, settings: Settings | None = None) -> tuple[np.ndarray, dict]:
    settings = settings or get_settings()
    texts = products[settings.embedding_text_column].fillna("").tolist()
    model = load_text_model(settings.text_model_name)
    vectors = embed_texts(texts, model, settings.embedding_batch_size)
    return vectors, describe_embeddings(products, vectors, settings)


def embeddings_path(settings: Settings) -> Path:
    return settings.artifacts_dir / settings.text_embeddings_file


def embeddings_description_path(settings: Settings) -> Path:
    return settings.artifacts_dir / settings.text_embeddings_description_file


def save_text_embeddings(vectors: np.ndarray, description: dict, settings: Settings | None = None) -> Path:
    settings = settings or get_settings()
    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    final_path = embeddings_path(settings)
    temporary_path = final_path.with_name(final_path.stem + ".partial.npy")
    np.save(temporary_path, vectors)
    os.replace(temporary_path, final_path)
    embeddings_description_path(settings).write_text(json.dumps(description, indent=2), encoding="utf-8")
    return final_path


def find_mismatches(products: pd.DataFrame, vectors: np.ndarray, description: dict, settings: Settings) -> list[str]:
    mismatches = []
    if vectors.shape != (description["rows"], description["dimensions"]):
        mismatches.append(f"the file holds {vectors.shape} but its description says ({description['rows']}, {description['dimensions']})")
    if len(vectors) != len(products):
        mismatches.append(f"{len(vectors)} vectors for {len(products)} products")
    if description["product_order_fingerprint"] != fingerprint_product_order(products["product_id"]):
        mismatches.append("the products are not in the order the vectors were built for")
    if description["model_name"] != settings.text_model_name:
        mismatches.append(f"built with {description['model_name']} but settings use {settings.text_model_name}")
    if description["text_column"] != settings.embedding_text_column:
        mismatches.append(f"built from column '{description['text_column']}' but settings use '{settings.embedding_text_column}'")
    return mismatches


def load_text_embeddings(products: pd.DataFrame, settings: Settings | None = None) -> np.ndarray:
    settings = settings or get_settings()
    if not embeddings_path(settings).exists():
        raise FileNotFoundError(f"No text embeddings at {embeddings_path(settings)}. Run scripts/build_artifacts.py first.")
    vectors = np.load(embeddings_path(settings))
    description = json.loads(embeddings_description_path(settings).read_text(encoding="utf-8"))
    mismatches = find_mismatches(products, vectors, description, settings)
    if mismatches:
        raise ValueError("Text embeddings do not match the products: " + "; ".join(mismatches))
    return vectors
