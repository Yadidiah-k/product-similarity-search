from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from similarity.config import Settings, get_settings
from similarity.normalization_steps import build_normalization_pipeline
from similarity.pipeline import Pipeline, PipelineStep, build_table_step

MANIFEST_FILE = "image_manifest.csv"
EMBEDDINGS_FILE = "image_embeddings.npy"
STATUS_OK = "ok"
STATUS_NO_IMAGE = "no_image"
NO_EMBEDDING_ROW = -1
MANIFEST_COLUMNS = ("product_id", "status", "phash_hex")


def get_manifest_path(settings: Settings) -> Path:
    return settings.artifacts_dir / MANIFEST_FILE


def get_embeddings_path(settings: Settings) -> Path:
    return settings.artifacts_dir / EMBEDDINGS_FILE


def require_file(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Image artifact not found: {path}. Run scripts/build_image_features.py first.")
    return path


def read_image_manifest(settings: Settings) -> pd.DataFrame:
    manifest = pd.read_csv(require_file(get_manifest_path(settings)), keep_default_na=False, dtype=str)
    missing = [column for column in MANIFEST_COLUMNS if column not in manifest.columns]
    if missing:
        raise ValueError(f"Image manifest is missing columns {missing}")
    if manifest["product_id"].duplicated().any():
        raise ValueError("Image manifest has duplicate product_id values")
    return manifest


def open_image_embeddings(settings: Settings) -> np.ndarray:
    return np.load(require_file(get_embeddings_path(settings)), mmap_mode="r")


def check_manifest_matches_embeddings(manifest: pd.DataFrame, embeddings: np.ndarray) -> None:
    if len(manifest) != embeddings.shape[0]:
        raise ValueError(f"Image manifest has {len(manifest)} rows but embeddings have {embeddings.shape[0]}")


def build_manifest_lookup(manifest: pd.DataFrame) -> pd.DataFrame:
    lookup = manifest.assign(row=np.arange(len(manifest)))
    lookup["phash"] = lookup["phash_hex"].replace("", None)
    return lookup.set_index("product_id")[["status", "phash", "row"]]


def attach_image_features(table: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    manifest = read_image_manifest(settings)
    check_manifest_matches_embeddings(manifest, open_image_embeddings(settings))
    lookup = build_manifest_lookup(manifest)
    matched = lookup.reindex(table["product_id"])
    status = matched["status"].fillna(STATUS_NO_IMAGE).to_numpy()
    is_ok = status == STATUS_OK
    rows = matched["row"].fillna(NO_EMBEDDING_ROW).astype(int).to_numpy()
    return table.assign(
        image_status=status,
        image_phash=pd.Series(matched["phash"].to_numpy(), index=table.index, dtype=object).where(is_ok, None),
        image_embedding_row=np.where(is_ok, rows, NO_EMBEDDING_ROW),
    )


def load_image_embeddings(table: pd.DataFrame, settings: Settings | None = None) -> tuple[np.ndarray, np.ndarray]:
    settings = settings or get_settings()
    source = open_image_embeddings(settings)
    rows = table["image_embedding_row"].to_numpy()
    valid = rows >= 0
    matrix = np.zeros((len(table), source.shape[1]), dtype=np.float32)
    matrix[valid] = source[rows[valid]]
    return matrix, valid


def build_image_step() -> PipelineStep:
    return build_table_step("attach_image_features", attach_image_features, ("product_id",))


def build_image_pipeline(settings: Settings | None = None) -> Pipeline:
    return build_normalization_pipeline(settings).copy().insert_step_after("clean_fields", build_image_step())
