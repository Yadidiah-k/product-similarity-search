from __future__ import annotations

import io
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Iterable, Optional

import httpx
import imagehash
import numpy as np
from PIL import Image

CLIP_MODEL_NAME = "clip-ViT-B-32"
DEFAULT_TIMEOUT_SECONDS = 15.0
DEFAULT_WORKERS = 16
DEFAULT_MAX_RETRIES = 2
RETRY_BACKOFF_SECONDS = 1.0


@dataclass
class DownloadResult:
    url: str
    content: Optional[bytes]
    failure_reason: Optional[str]

    @property
    def succeeded(self) -> bool:
        return self.content is not None


def is_transient_failure(reason: str) -> bool:
    if reason in ("timeout", "http_429"):
        return True
    if reason.startswith("http_5"):
        return True
    return not reason.startswith("http_")


def download_image_once(
    url: str, client: httpx.Client, timeout: float
) -> DownloadResult:
    try:
        response = client.get(url, timeout=timeout)
        response.raise_for_status()
        return DownloadResult(url, response.content, None)
    except httpx.HTTPStatusError as error:
        return DownloadResult(url, None, f"http_{error.response.status_code}")
    except httpx.TimeoutException:
        return DownloadResult(url, None, "timeout")
    except httpx.HTTPError as error:
        return DownloadResult(url, None, f"{type(error).__name__}")


def download_image(
    url: str,
    client: httpx.Client,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> DownloadResult:
    result = download_image_once(url, client, timeout)
    for attempt in range(max_retries):
        if result.succeeded or not is_transient_failure(result.failure_reason):
            break
        time.sleep(RETRY_BACKOFF_SECONDS * 2**attempt)
        result = download_image_once(url, client, timeout)
    return result


def download_images_concurrently(
    urls: Iterable[str],
    workers: int = DEFAULT_WORKERS,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> list[DownloadResult]:
    url_list = list(urls)
    limits = httpx.Limits(max_connections=workers, max_keepalive_connections=workers)
    with httpx.Client(limits=limits, follow_redirects=True) as client:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(
                pool.map(lambda url: download_image(url, client, timeout), url_list)
            )


def decode_image(content: bytes) -> Optional[Image.Image]:
    try:
        image = Image.open(io.BytesIO(content))
        image.load()
        return image.convert("RGB")
    except Exception:
        return None


def load_image_batch(results: Iterable[DownloadResult]) -> list[Optional[Image.Image]]:
    return [
        decode_image(result.content) if result.content is not None else None
        for result in results
    ]


def compute_perceptual_hash(image: Image.Image) -> imagehash.ImageHash:
    return imagehash.phash(image)


def hamming_distance(first: imagehash.ImageHash, second: imagehash.ImageHash) -> int:
    return int(first - second)


def load_clip_model(model_name: str = CLIP_MODEL_NAME):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def embed_images_with_clip(
    images: list[Image.Image], model=None, batch_size: int = 32
) -> np.ndarray:
    clip_model = model if model is not None else load_clip_model()
    embeddings = clip_model.encode(
        images,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return embeddings.astype(np.float32)


def cosine_similarity_matrix(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left_unit = left / np.linalg.norm(left, axis=1, keepdims=True)
    right_unit = right / np.linalg.norm(right, axis=1, keepdims=True)
    return left_unit @ right_unit.T
