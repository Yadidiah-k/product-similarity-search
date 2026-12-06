import time
from collections import Counter

import numpy as np

from similarity.data import load_clean
from similarity.images import (
    compute_perceptual_hash,
    cosine_similarity_matrix,
    download_images_concurrently,
    embed_images_with_clip,
    hamming_distance,
    load_clip_model,
    load_image_batch,
)

SAMPLE_SIZE = 200
RANDOM_PAIR_COUNT = 200
FULL_CATALOG_SIZE = 29_529
EXTRA_DUPLICATE_GROUPS = 30


def summarize_distribution(name: str, values: list[float]) -> None:
    array = np.array(values, dtype=float)
    print(
        f"{name}: n={len(array)} min={array.min():.4f} "
        f"median={np.median(array):.4f} max={array.max():.4f}"
    )


def pick_shared_image_pairs(catalog) -> list[tuple[str, str]]:
    with_image = catalog[catalog["image_url"].notna()]
    pairs = []
    for url, group in with_image.groupby("image_url"):
        if len(group) > 1:
            pairs.append((url, url))
    return pairs[:EXTRA_DUPLICATE_GROUPS]


def main() -> None:
    catalog = load_clean()
    with_image = catalog[catalog["image_url"].notna()]
    sample = with_image.sample(SAMPLE_SIZE, random_state=0)
    sample_urls = sample["image_url"].tolist()

    shared_pairs = pick_shared_image_pairs(catalog)
    extra_urls = [url for url, _ in shared_pairs if url not in set(sample_urls)]
    all_urls = sample_urls + extra_urls

    start = time.perf_counter()
    results = download_images_concurrently(all_urls)
    download_seconds = time.perf_counter() - start

    succeeded = [r for r in results if r.succeeded]
    failed = [r for r in results if not r.succeeded]
    print(f"urls requested: {len(all_urls)} (sample {len(sample_urls)} + extra {len(extra_urls)})")
    print(f"download succeeded: {len(succeeded)}  failed: {len(failed)}")
    print(f"failure reasons: {dict(Counter(r.failure_reason for r in failed))}")
    average_bytes = np.mean([len(r.content) for r in succeeded])
    print(f"average image bytes: {average_bytes:.0f}")
    print(f"download seconds: {download_seconds:.2f} ({len(all_urls) / download_seconds:.1f} images/s)")

    images = load_image_batch(results)
    decoded = {r.url: img for r, img in zip(results, images) if img is not None}
    print(f"decoded ok: {len(decoded)} of {len(succeeded)}")
    urls = list(decoded)
    image_list = [decoded[u] for u in urls]
    index_of = {u: i for i, u in enumerate(urls)}

    start = time.perf_counter()
    hashes = [compute_perceptual_hash(img) for img in image_list]
    phash_seconds = time.perf_counter() - start
    print(f"phash seconds: {phash_seconds:.3f} ({len(hashes) / phash_seconds:.1f} images/s)")

    model = load_clip_model()
    start = time.perf_counter()
    embeddings = embed_images_with_clip(image_list, model=model)
    clip_seconds = time.perf_counter() - start
    print(f"clip seconds (model already loaded): {clip_seconds:.2f} ({len(image_list) / clip_seconds:.2f} images/s)")
    norms = np.linalg.norm(embeddings, axis=1)
    print(f"embedding shape: {embeddings.shape} dtype={embeddings.dtype}")
    print(f"norm min={norms.min():.6f} max={norms.max():.6f}")

    similarity = cosine_similarity_matrix(embeddings, embeddings)

    shared_group_pairs = []
    with_image = catalog[catalog["image_url"].notna()]
    for url, _ in shared_pairs:
        if url in index_of:
            ids = with_image.loc[with_image["image_url"] == url, "product_id"].tolist()
            shared_group_pairs.append((url, ids[0], ids[1]))
    print(f"shared-image_url pairs measured: {len(shared_group_pairs)}")
    print("note: a shared image_url means identical bytes, so these pairs are the same file")
    shared_hamming = [hamming_distance(hashes[index_of[u]], hashes[index_of[u]]) for u, _, _ in shared_group_pairs]
    shared_cosine = [float(similarity[index_of[u], index_of[u]]) for u, _, _ in shared_group_pairs]
    summarize_distribution("shared-url hamming", shared_hamming)
    summarize_distribution("shared-url clip cosine", shared_cosine)

    generator = np.random.default_rng(0)
    random_hamming, random_cosine = [], []
    while len(random_hamming) < RANDOM_PAIR_COUNT:
        i, j = generator.integers(0, len(urls), size=2)
        if i == j:
            continue
        random_hamming.append(hamming_distance(hashes[i], hashes[j]))
        random_cosine.append(float(similarity[i, j]))
    summarize_distribution("random-pair hamming", random_hamming)
    summarize_distribution("random-pair clip cosine", random_cosine)

    per_image_download = download_seconds / len(all_urls)
    per_image_phash = phash_seconds / len(hashes)
    per_image_clip = clip_seconds / len(image_list)
    print("EXTRAPOLATION (not measured) to", FULL_CATALOG_SIZE, "images, linear from the rates above:")
    print(f"  download ~ {per_image_download * FULL_CATALOG_SIZE / 60:.1f} min")
    print(f"  phash ~ {per_image_phash * FULL_CATALOG_SIZE / 60:.1f} min")
    print(f"  clip ~ {per_image_clip * FULL_CATALOG_SIZE / 60:.1f} min")


if __name__ == "__main__":
    main()
