from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from similarity.config import Settings, get_settings
from similarity.pipeline import PipelineState, PipelineStep

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


def load_text_model(model_name: str) -> SentenceTransformer:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def encode_texts(texts: list[str], model: SentenceTransformer, batch_size: int) -> np.ndarray:
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return vectors.astype(np.float32)


def hash_product_ids(product_ids: pd.Series) -> str:
    joined = "|".join(product_ids.astype(str))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]


def build_embedding_metadata(table: pd.DataFrame, embeddings: np.ndarray, settings: Settings) -> dict:
    import sentence_transformers

    return {
        "model_name": settings.text_model_name,
        "text_column": settings.embedding_text_column,
        "rows": int(embeddings.shape[0]),
        "dimensions": int(embeddings.shape[1]),
        "product_id_hash": hash_product_ids(table["product_id"]),
        "sentence_transformers_version": sentence_transformers.__version__,
    }


def replace_file_atomically(temporary_path: Path, final_path: Path) -> None:
    os.replace(temporary_path, final_path)


def save_text_embeddings(embeddings: np.ndarray, metadata: dict, settings: Settings) -> tuple[Path, Path]:
    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    vectors_path = settings.artifacts_dir / settings.text_embeddings_file
    metadata_path = settings.artifacts_dir / settings.text_embeddings_metadata_file
    temporary_vectors = vectors_path.with_name(vectors_path.stem + ".tmp.npy")
    np.save(temporary_vectors, embeddings)
    replace_file_atomically(temporary_vectors, vectors_path)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return vectors_path, metadata_path


def read_embedding_metadata(settings: Settings) -> dict:
    metadata_path = settings.artifacts_dir / settings.text_embeddings_metadata_file
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing embedding metadata file: {metadata_path}")
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def load_text_embeddings(table: pd.DataFrame, settings: Settings | None = None) -> np.ndarray:
    settings = settings or get_settings()
    vectors_path = settings.artifacts_dir / settings.text_embeddings_file
    if not vectors_path.exists():
        raise FileNotFoundError(f"Missing text embeddings file: {vectors_path}")
    metadata = read_embedding_metadata(settings)
    embeddings = np.load(vectors_path)
    problems = []
    if embeddings.shape != (metadata["rows"], metadata["dimensions"]):
        problems.append(f"file shape {embeddings.shape} does not match metadata")
    if embeddings.shape[0] != len(table):
        problems.append(f"{embeddings.shape[0]} embedding rows but {len(table)} products")
    if metadata["product_id_hash"] != hash_product_ids(table["product_id"]):
        problems.append("product order or ids differ from the table the embeddings were built from")
    if metadata["text_column"] != settings.embedding_text_column:
        problems.append(f"built from column '{metadata['text_column']}' but settings use '{settings.embedding_text_column}'")
    if metadata["model_name"] != settings.text_model_name:
        problems.append(f"built with model '{metadata['model_name']}' but settings use '{settings.text_model_name}'")
    if problems:
        raise ValueError("Text embeddings do not match the table: " + "; ".join(problems))
    return embeddings


def embed_text_step(state: PipelineState, settings: Settings) -> PipelineState:
    texts = state.table[settings.embedding_text_column].fillna("").tolist()
    started = time.perf_counter()
    model = load_text_model(settings.text_model_name)
    embeddings = encode_texts(texts, model, settings.embedding_batch_size)
    state.metrics["text_embedding_seconds"] = round(time.perf_counter() - started, 1)
    state.artifacts["text_embeddings"] = embeddings
    state.artifacts["text_embedding_metadata"] = build_embedding_metadata(state.table, embeddings, settings)
    return state


def save_text_embeddings_step(state: PipelineState, settings: Settings) -> PipelineState:
    save_text_embeddings(state.artifacts["text_embeddings"], state.artifacts["text_embedding_metadata"], settings)
    return state


def build_text_embedding_steps() -> list[PipelineStep]:
    return [
        PipelineStep("embed_text", embed_text_step, ("product_id", "text")),
        PipelineStep("save_text_embeddings", save_text_embeddings_step),
    ]
