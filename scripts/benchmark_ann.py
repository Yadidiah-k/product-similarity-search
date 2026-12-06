import sys
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from similarity.ann_index import (
    apply_pca_projection,
    build_exact_index,
    build_hnsw_index,
    compute_overlap_recall,
    compute_tie_aware_recall,
    drop_self_matches,
    fit_pca_projection,
    measure_index_size_mb,
    measure_single_query_latency_ms,
    search_index,
    set_search_depth,
)
from similarity.config import get_settings
from similarity.copurchase import collect_target_positions
from similarity.eda import to_markdown
from similarity.embeddings import load_text_embeddings

TOP_K = 10
POOL_K = 200
LATENCY_QUERIES = 500
ACCURACY_QUERIES = 2000
SEED = 0


def find_target_recall(retrieved: np.ndarray, query_positions: np.ndarray, targets: dict[int, set[int]]) -> float:
    recalls = [len(set(row) & targets[query]) / len(targets[query]) for row, query in zip(retrieved, query_positions)]
    return float(np.mean(recalls))


def evaluate_variant(name, index, vectors, accuracy_positions, truth_ids, target_positions, targets, search_depths=(None,), original_vectors=None):
    rows = []
    for depth in search_depths:
        if depth is not None:
            set_search_depth(index, depth)
        _, ids = search_index(index, vectors[accuracy_positions], TOP_K + 1)
        approximate = drop_self_matches(ids, accuracy_positions, TOP_K)
        reference_vectors = vectors if original_vectors is None else original_vectors
        latency_p50, latency_p95 = measure_single_query_latency_ms(index, vectors[accuracy_positions[:LATENCY_QUERIES]], TOP_K + 1)
        if depth is not None:
            set_search_depth(index, max(depth, POOL_K))
        _, pool_ids = search_index(index, vectors[target_positions], POOL_K + 1)
        pool = drop_self_matches(pool_ids, target_positions, POOL_K)
        rows.append(
            {
                "variant": name if depth is None else f"{name} efSearch={depth}",
                "recall@10 vs exact 384-d": round(compute_overlap_recall(approximate, truth_ids), 4),
                "tie-aware recall@10": round(compute_tie_aware_recall(approximate, accuracy_positions, reference_vectors, truth_ids), 4),
                "co-purchase targets in top 10": round(find_target_recall(pool[:, :TOP_K], target_positions, targets), 4),
                "co-purchase targets in top 200": round(find_target_recall(pool, target_positions, targets), 4),
                "latency p50 ms": round(latency_p50, 3),
                "latency p95 ms": round(latency_p95, 3),
                "index MB": round(measure_index_size_mb(index), 1),
            }
        )
    return rows


def main() -> None:
    settings = get_settings()
    products = pd.read_parquet(settings.artifacts_dir / "products.parquet")
    vectors = np.ascontiguousarray(load_text_embeddings(products, settings), dtype=np.float32)
    targets = collect_target_positions(products)
    target_positions = np.array(sorted(targets))
    rng = np.random.default_rng(SEED)
    accuracy_positions = rng.choice(len(vectors), ACCURACY_QUERIES, replace=False)

    exact_index = build_exact_index(vectors)
    _, truth = search_index(exact_index, vectors[accuracy_positions], TOP_K + 1)
    truth_ids = drop_self_matches(truth, accuracy_positions, TOP_K)

    faiss.omp_set_num_threads(1)
    rows = evaluate_variant("exact flat 384-d", exact_index, vectors, accuracy_positions, truth_ids, target_positions, targets)
    build_rows = [("exact flat 384-d", 0.0)]

    for neighbours in (16, 32):
        started = time.perf_counter()
        faiss.omp_set_num_threads(8)
        index = build_hnsw_index(vectors, neighbours, 200, 64)
        build_seconds = time.perf_counter() - started
        faiss.omp_set_num_threads(1)
        label = f"HNSW M={neighbours} efConstruction=200"
        rows += evaluate_variant(label, index, vectors, accuracy_positions, truth_ids, target_positions, targets, (16, 64, 256))
        build_rows.append((label, round(build_seconds, 1)))

    for components, whiten in ((64, False), (128, False), (256, False), (128, True)):
        projection = fit_pca_projection(vectors, components, whiten)
        reduced = np.ascontiguousarray(apply_pca_projection(projection, vectors))
        kept = float(projection.explained_variance_ratio_.sum())
        label = f"PCA {components}-d{' whitened' if whiten else ''} (variance kept {kept:.1%}) + exact"
        rows += evaluate_variant(label, build_exact_index(reduced), reduced, accuracy_positions, truth_ids, target_positions, targets, original_vectors=vectors)
    projection = fit_pca_projection(vectors, 128)
    reduced = np.ascontiguousarray(apply_pca_projection(projection, vectors))
    faiss.omp_set_num_threads(8)
    index = build_hnsw_index(reduced, 16, 200, 64)
    faiss.omp_set_num_threads(1)
    rows += evaluate_variant("PCA 128-d + HNSW M=16", index, reduced, accuracy_positions, truth_ids, target_positions, targets, (64, 256), original_vectors=vectors)

    report = "\n".join([
        "# ANN and PCA benchmark\n",
        f"{ACCURACY_QUERIES} random queries for recall against the exact 384-d top 10; latency over {LATENCY_QUERIES} single queries; co-purchase columns use all {len(target_positions)} queries that have co-purchase targets.\n",
        to_markdown(pd.DataFrame(rows)),
        "\nHNSW build time (seconds)\n",
        to_markdown(pd.DataFrame(build_rows, columns=["variant", "seconds"])),
    ])
    Path("reports/ann_benchmark.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
