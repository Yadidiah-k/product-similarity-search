from __future__ import annotations

import io
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from similarity.config import Settings, get_settings

PHOTO_OK = "ok"
PHOTO_UNREADABLE = "unreadable"


@dataclass
class DownloadedPhoto:
    url: str
    content: bytes | None
    failure: str | None


def is_worth_retrying(failure: str) -> bool:
    if failure in ("timeout", "http_429"):
        return True
    if failure.startswith("http_5"):
        return True
    return not failure.startswith("http_")


def download_photo_once(url: str, client, timeout_seconds: float) -> DownloadedPhoto:
    import httpx

    try:
        response = client.get(url, timeout=timeout_seconds)
        response.raise_for_status()
        return DownloadedPhoto(url, response.content, None)
    except httpx.HTTPStatusError as error:
        return DownloadedPhoto(url, None, f"http_{error.response.status_code}")
    except httpx.TimeoutException:
        return DownloadedPhoto(url, None, "timeout")
    except httpx.HTTPError as error:
        return DownloadedPhoto(url, None, type(error).__name__)


def download_photo(url: str, client, settings: Settings) -> DownloadedPhoto:
    photo = download_photo_once(url, client, settings.photo_timeout_seconds)
    for attempt in range(settings.photo_download_retries):
        if photo.content is not None or not is_worth_retrying(photo.failure):
            break
        time.sleep(settings.photo_retry_wait_seconds * 2**attempt)
        photo = download_photo_once(url, client, settings.photo_timeout_seconds)
    return photo


def download_photos(urls: list[str], settings: Settings) -> list[DownloadedPhoto]:
    import httpx

    limits = httpx.Limits(max_connections=settings.photo_download_workers)
    with httpx.Client(limits=limits, follow_redirects=True) as client:
        with ThreadPoolExecutor(max_workers=settings.photo_download_workers) as pool:
            return list(pool.map(lambda url: download_photo(url, client, settings), urls))


def open_photo(content: bytes):
    from PIL import Image

    try:
        photo = Image.open(io.BytesIO(content))
        photo.load()
        return photo.convert("RGB")
    except Exception:
        return None


def load_image_model(model_name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def embed_photos(photos: list, model, batch_size: int) -> np.ndarray:
    vectors = model.encode(photos, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    return vectors.astype(np.float32)


def photo_manifest_path(settings: Settings) -> Path:
    return settings.artifacts_dir / settings.image_manifest_file


def image_vectors_path(settings: Settings) -> Path:
    return settings.artifacts_dir / settings.image_vectors_file


def batch_paths(settings: Settings, batch_number: int) -> tuple[Path, Path]:
    stem = settings.artifacts_dir / "image_batches" / f"batch_{batch_number:05d}"
    return stem.with_suffix(".csv"), stem.with_suffix(".npy")


def embed_photo_batch(batch: pd.DataFrame, model, settings: Settings) -> tuple[pd.DataFrame, np.ndarray]:
    downloads = download_photos(batch["image_url"].tolist(), settings)
    statuses, readable_rows, readable_photos = [], [], []
    for row, download in enumerate(downloads):
        photo = open_photo(download.content) if download.content is not None else None
        if download.content is None:
            statuses.append(download.failure)
        elif photo is None:
            statuses.append(PHOTO_UNREADABLE)
        else:
            statuses.append(PHOTO_OK)
            readable_rows.append(row)
            readable_photos.append(photo)
    vectors = np.zeros((len(batch), settings.image_vector_dimensions), dtype=np.float32)
    if readable_photos:
        vectors[readable_rows] = embed_photos(readable_photos, model, settings.image_batch_size)
    manifest = pd.DataFrame({"product_id": batch["product_id"].tolist(), "image_url": batch["image_url"].tolist(), "status": statuses})
    return manifest, vectors


def save_batch(manifest: pd.DataFrame, vectors: np.ndarray, settings: Settings, batch_number: int) -> None:
    manifest_path, vectors_path = batch_paths(settings, batch_number)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(vectors_path, vectors)
    manifest.to_csv(manifest_path, index=False)


def combine_batches(settings: Settings, batch_count: int) -> pd.DataFrame:
    manifests, vectors = [], []
    for batch_number in range(batch_count):
        manifest_path, vectors_path = batch_paths(settings, batch_number)
        manifests.append(pd.read_csv(manifest_path, keep_default_na=False, dtype=str))
        vectors.append(np.load(vectors_path))
    manifest = pd.concat(manifests, ignore_index=True)
    manifest.to_csv(photo_manifest_path(settings), index=False)
    np.save(image_vectors_path(settings), np.vstack(vectors))
    return manifest


def build_image_vectors(products: pd.DataFrame, settings: Settings | None = None) -> pd.DataFrame:
    settings = settings or get_settings()
    with_photo = products[products["image_url"].notna()].reset_index(drop=True)
    batch_count = (len(with_photo) + settings.image_download_batch - 1) // settings.image_download_batch
    model = load_image_model(settings.image_model_name)
    for batch_number in range(batch_count):
        manifest_path, vectors_path = batch_paths(settings, batch_number)
        if manifest_path.exists() and vectors_path.exists():
            continue
        start = batch_number * settings.image_download_batch
        batch = with_photo.iloc[start:start + settings.image_download_batch]
        manifest, vectors = embed_photo_batch(batch, model, settings)
        save_batch(manifest, vectors, settings, batch_number)
        print(f"photo batch {batch_number + 1}/{batch_count}: {int((manifest['status'] == PHOTO_OK).sum())} of {len(batch)} embedded", flush=True)
    return combine_batches(settings, batch_count)


def load_image_vectors(products: pd.DataFrame, settings: Settings | None = None) -> tuple[np.ndarray, np.ndarray]:
    settings = settings or get_settings()
    if not photo_manifest_path(settings).exists() or not image_vectors_path(settings).exists():
        raise FileNotFoundError(f"No image vectors in {settings.artifacts_dir}. Run scripts/build_artifacts.py --with-images.")
    manifest = pd.read_csv(photo_manifest_path(settings), keep_default_na=False, dtype=str)
    stored_vectors = np.load(image_vectors_path(settings), mmap_mode="r")
    if len(manifest) != len(stored_vectors):
        raise ValueError(f"The photo manifest lists {len(manifest)} products but there are {len(stored_vectors)} image vectors")
    row_of_product = pd.Series(np.arange(len(manifest)), index=manifest["product_id"])
    status_of_product = pd.Series(manifest["status"].to_numpy(), index=manifest["product_id"])
    rows = row_of_product.reindex(products["product_id"]).to_numpy()
    has_vector = (status_of_product.reindex(products["product_id"]).to_numpy() == PHOTO_OK) & ~pd.isna(rows)
    vectors = np.zeros((len(products), stored_vectors.shape[1]), dtype=np.float32)
    vectors[has_vector] = stored_vectors[rows[has_vector].astype(int)]
    return vectors, has_vector
