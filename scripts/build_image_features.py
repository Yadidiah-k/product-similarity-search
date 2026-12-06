import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from similarity.data import load_clean
from similarity.images import (
    compute_perceptual_hash,
    download_images_concurrently,
    embed_images_with_clip,
    load_clip_model,
    load_image_batch,
)

ARTIFACTS_DIR = Path("artifacts")
CHUNK_DIR = ARTIFACTS_DIR / "image_chunks"
CHUNK_SIZE = 500
EMBEDDING_DIMENSION = 512
STATUS_OK = "ok"
STATUS_DECODE_ERROR = "decode_error"


def chunk_paths(chunk_index: int) -> tuple[Path, Path, Path]:
    stem = CHUNK_DIR / f"chunk_{chunk_index:05d}"
    return (
        stem.with_suffix(".csv"),
        stem.with_suffix(".npy"),
        stem.with_suffix(".json"),
    )


def chunk_is_finished(chunk_index: int) -> bool:
    return all(path.exists() for path in chunk_paths(chunk_index))


def save_chunk(
    chunk_index: int, manifest: pd.DataFrame, embeddings: np.ndarray, timings: dict
) -> None:
    csv_path, npy_path, json_path = chunk_paths(chunk_index)
    temporary_csv = csv_path.with_name(csv_path.name + ".tmp")
    temporary_npy = npy_path.with_name(npy_path.name + ".tmp")
    manifest.to_csv(temporary_csv, index=False)
    with open(temporary_npy, "wb") as handle:
        np.save(handle, embeddings)
    temporary_csv.replace(csv_path)
    temporary_npy.replace(npy_path)
    json_path.write_text(json.dumps(timings))


def process_chunk(chunk: pd.DataFrame, clip_model) -> tuple[pd.DataFrame, np.ndarray, dict]:
    urls = chunk["image_url"].tolist()

    started = time.perf_counter()
    downloads = download_images_concurrently(urls)
    download_seconds = time.perf_counter() - started

    started = time.perf_counter()
    images = load_image_batch(downloads)
    decode_seconds = time.perf_counter() - started

    statuses, byte_counts, hashes, valid_positions = [], [], [], []
    valid_images = []
    started = time.perf_counter()
    for position, (download, image) in enumerate(zip(downloads, images)):
        if not download.succeeded:
            statuses.append(download.failure_reason)
            byte_counts.append(0)
            hashes.append("")
        elif image is None:
            statuses.append(STATUS_DECODE_ERROR)
            byte_counts.append(len(download.content))
            hashes.append("")
        else:
            statuses.append(STATUS_OK)
            byte_counts.append(len(download.content))
            hashes.append(str(compute_perceptual_hash(image)))
            valid_positions.append(position)
            valid_images.append(image)
    phash_seconds = time.perf_counter() - started

    embeddings = np.zeros((len(chunk), EMBEDDING_DIMENSION), dtype=np.float32)
    started = time.perf_counter()
    if valid_images:
        embeddings[valid_positions] = embed_images_with_clip(valid_images, model=clip_model)
    clip_seconds = time.perf_counter() - started

    manifest = pd.DataFrame(
        {
            "product_id": chunk["product_id"].tolist(),
            "image_url": urls,
            "status": statuses,
            "bytes": byte_counts,
            "phash_hex": hashes,
        }
    )
    timings = {
        "download": download_seconds,
        "decode": decode_seconds,
        "phash": phash_seconds,
        "clip": clip_seconds,
    }
    return manifest, embeddings, timings


def assemble_outputs(chunk_count: int, wall_seconds: float, model_load_seconds: float) -> None:
    manifests, embedding_blocks, stage_seconds = [], [], Counter()
    for chunk_index in range(chunk_count):
        csv_path, npy_path, json_path = chunk_paths(chunk_index)
        manifests.append(pd.read_csv(csv_path, keep_default_na=False))
        embedding_blocks.append(np.load(npy_path))
        stage_seconds.update(json.loads(json_path.read_text()))
    manifest = pd.concat(manifests, ignore_index=True)
    embeddings = np.vstack(embedding_blocks)
    manifest.to_csv(ARTIFACTS_DIR / "image_manifest.csv", index=False)
    np.save(ARTIFACTS_DIR / "image_embeddings.npy", embeddings)

    status_counts = manifest["status"].value_counts()
    failures = status_counts.drop(STATUS_OK, errors="ignore")
    lines = [
        f"products with image_url: {len(manifest)}",
        f"ok: {int(status_counts.get(STATUS_OK, 0))}",
        f"failed: {int(failures.sum())}",
        "failures by reason:",
        *[f"  {reason}: {count}" for reason, count in failures.items()],
        "seconds per stage (summed over chunks, all runs):",
        *[f"  {stage}: {seconds:.1f}" for stage, seconds in stage_seconds.items()],
        f"model load seconds (this run): {model_load_seconds:.1f}",
        f"wall seconds (this run): {wall_seconds:.1f}",
    ]
    (ARTIFACTS_DIR / "image_run_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    run_started = time.perf_counter()
    CHUNK_DIR.mkdir(parents=True, exist_ok=True)
    catalog = load_clean()
    targets = catalog[catalog["image_url"].notna()].reset_index(drop=True)
    chunk_count = (len(targets) + CHUNK_SIZE - 1) // CHUNK_SIZE
    print(f"products with image_url: {len(targets)}, chunks: {chunk_count}", flush=True)

    started = time.perf_counter()
    clip_model = load_clip_model()
    model_load_seconds = time.perf_counter() - started

    for chunk_index in range(chunk_count):
        if chunk_is_finished(chunk_index):
            continue
        chunk = targets.iloc[chunk_index * CHUNK_SIZE : (chunk_index + 1) * CHUNK_SIZE]
        manifest, embeddings, timings = process_chunk(chunk, clip_model)
        save_chunk(chunk_index, manifest, embeddings, timings)
        failed = int((manifest["status"] != STATUS_OK).sum())
        elapsed = time.perf_counter() - run_started
        print(
            f"chunk {chunk_index + 1}/{chunk_count} failed={failed} elapsed={elapsed:.0f}s",
            flush=True,
        )

    assemble_outputs(chunk_count, time.perf_counter() - run_started, model_load_seconds)


if __name__ == "__main__":
    main()
