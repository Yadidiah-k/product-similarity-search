import argparse
import os
import sys
import time
from pathlib import Path

import faiss
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from similarity.config import get_settings
from similarity.embeddings import load_text_embeddings
from similarity.index import build_text_index, load_text_index, nearest_rows
from similarity.products import load_products

TIE_TOLERANCE = 1e-5
ALL_CORES = os.cpu_count() or 1


def brute_force_top_k(vectors: np.ndarray, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    scores = vectors @ query
    top = np.argpartition(-scores, k - 1)[:k]
    order = top[np.argsort(-scores[top])]
    return order, scores[order]


def tie_aware_recall(vectors: np.ndarray, query: np.ndarray, found_rows: np.ndarray, kth_exact_score: float, k: int) -> float:
    found_rows = found_rows[found_rows >= 0][:k]
    found_scores = vectors[found_rows] @ query
    return min(int((found_scores >= kth_exact_score - TIE_TOLERANCE).sum()), k) / k


def search_hnsw(index, query: np.ndarray, k: int, search_width: int) -> np.ndarray:
    parameters = faiss.SearchParametersHNSW(efSearch=search_width)
    _, rows = index.search(np.ascontiguousarray(query.reshape(1, -1), dtype=np.float32), k, params=parameters)
    return rows[0]


def time_each_query(queries: np.ndarray, search) -> tuple[list, list[float]]:
    results, milliseconds = [], []
    for query in queries:
        started = time.perf_counter()
        results.append(search(query))
        milliseconds.append((time.perf_counter() - started) * 1000)
    return results, milliseconds


def describe_latency(milliseconds: list[float]) -> str:
    return f"{np.percentile(milliseconds, 50):.2f} / {np.percentile(milliseconds, 95):.2f}"


def exact_kth_scores(vectors: np.ndarray, queries: np.ndarray, k: int) -> np.ndarray:
    return np.array([brute_force_top_k(vectors, query, k)[1][-1] for query in queries])


def compare_variants(vectors: np.ndarray, index, queries: np.ndarray, k: int, search_widths: list[int], served_search=None) -> list[str]:
    kth_scores = exact_kth_scores(vectors, queries, k)
    _, exact_ms = time_each_query(queries, lambda query: brute_force_top_k(vectors, query, k)[0])
    rows = [f"| Exact (brute force) | {k} | 1.000 | {describe_latency(exact_ms)} |"]
    variants = [(f"HNSW, efSearch {width}", lambda query, width=width: search_hnsw(index, query, k, width)) for width in search_widths]
    if served_search is not None:
        variants.append(("HNSW as served (`nearest_rows`)", served_search))
    for name, search in variants:
        found, milliseconds = time_each_query(queries, search)
        recall = np.mean([tie_aware_recall(vectors, query, rows_found, kth, k) for query, rows_found, kth in zip(queries, found, kth_scores)])
        rows.append(f"| {name} | {k} | {recall:.3f} | {describe_latency(milliseconds)} |")
    return rows


def measure_real_catalogue(query_count: int, seed: int) -> list[str]:
    settings = get_settings()
    products = load_products(settings)
    vectors = load_text_embeddings(products, settings)
    index = load_text_index(products, settings)
    queries = vectors[np.random.default_rng(seed).choice(len(vectors), query_count, replace=False)]
    faiss.omp_set_num_threads(ALL_CORES)
    started = time.perf_counter()
    rebuilt = build_text_index(vectors, settings)
    build_seconds = time.perf_counter() - started
    faiss.omp_set_num_threads(1)
    index_megabytes = len(faiss.serialize_index(rebuilt)) / 1e6
    served = lambda query: nearest_rows(index, query, settings.candidate_pool_size)
    lines = [
        f"## Real catalogue: {len(vectors):,} MiniLM vectors, {vectors.shape[1]} dimensions",
        "",
        f"{query_count} catalogue products as queries. HNSW: {settings.hnsw_links_per_node} links per node, build width {settings.hnsw_build_search_width}. "
        f"Build time {build_seconds:.1f} s, index {index_megabytes:.0f} MB (raw vectors {vectors.nbytes / 1e6:.0f} MB).",
        "",
        "| Method | k | Recall@k vs exact | Latency p50 / p95 (ms) |",
        "|---|---|---|---|",
    ]
    lines += compare_variants(vectors, index, queries, 10, [16, 64, 256])
    lines += compare_variants(vectors, index, queries, settings.candidate_pool_size, [64, 200, 256, 512], served)
    lines += ["", *measure_dimensionality_reduction(vectors, queries, [64, 128, 256])]
    return lines + [""]


def measure_dimensionality_reduction(vectors: np.ndarray, queries: np.ndarray, dimension_options: list[int]) -> list[str]:
    from sklearn.decomposition import PCA

    lines = [
        "### PCA before exact search",
        "",
        "Vectors are projected to fewer dimensions, re-normalised, and searched exactly in the smaller space. Recall is against exact search on the full 384 dimensions.",
        "",
        "| Dimensions | Variance kept | Recall@10 | Recall@200 | Latency p50 (ms) | Vectors (MB) |",
        "|---|---|---|---|---|---|",
    ]
    exact_kth = {k: exact_kth_scores(vectors, queries, k) for k in (10, 200)}
    for dimensions in dimension_options:
        pca = PCA(n_components=dimensions, random_state=0).fit(vectors)
        reduced = pca.transform(vectors).astype(np.float32)
        reduced /= np.linalg.norm(reduced, axis=1, keepdims=True)
        reduced_queries = pca.transform(queries).astype(np.float32)
        reduced_queries /= np.linalg.norm(reduced_queries, axis=1, keepdims=True)
        recalls = {}
        for k in (10, 200):
            found, milliseconds = time_each_query(reduced_queries, lambda query, k=k: brute_force_top_k(reduced, query, k)[0])
            recalls[k] = np.mean([tie_aware_recall(vectors, query, rows, kth, k) for query, rows, kth in zip(queries, found, exact_kth[k])])
            if k == 10:
                latency_10 = np.percentile(milliseconds, 50)
        lines.append(
            f"| {dimensions} | {pca.explained_variance_ratio_.sum():.1%} | {recalls[10]:.3f} | {recalls[200]:.3f} | {latency_10:.2f} | {reduced.nbytes / 1e6:.0f} |"
        )
    return lines


def make_synthetic_catalogue(base: np.ndarray, size: int, noise: float, generator: np.random.Generator) -> np.ndarray:
    vectors = base[generator.integers(0, len(base), size)] + generator.normal(0, noise, (size, base.shape[1])).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.ascontiguousarray(vectors, dtype=np.float32)


def measure_scaling(sizes: list[int], query_count: int, noise: float, seed: int) -> list[str]:
    settings = get_settings()
    products = load_products(settings)
    base = load_text_embeddings(products, settings)
    generator = np.random.default_rng(seed)
    lines = [
        "## Scaling: synthetic catalogues",
        "",
        f"Each synthetic product is a real product vector plus Gaussian noise (sigma {noise}), renormalised, so the catalogue keeps the real clusters. "
        f"{query_count} queries made the same way and not in the catalogue. HNSW at the served settings, efSearch 256.",
        "",
        "| Products | Build (s) | Exact p50 (ms) | HNSW p50 (ms) | Speed-up | Recall@10 | Recall@200 |",
        "|---|---|---|---|---|---|---|",
    ]
    for size in sizes:
        vectors = make_synthetic_catalogue(base, size, noise, generator)
        queries = make_synthetic_catalogue(base, query_count, noise, generator)
        faiss.omp_set_num_threads(ALL_CORES)
        started = time.perf_counter()
        index = build_text_index(vectors, settings)
        build_seconds = time.perf_counter() - started
        faiss.omp_set_num_threads(1)
        _, exact_ms = time_each_query(queries, lambda query: brute_force_top_k(vectors, query, 10)[0])
        recalls = {}
        for k in (10, 200):
            kth_scores = exact_kth_scores(vectors, queries, k)
            found, hnsw_ms = time_each_query(queries, lambda query, k=k: search_hnsw(index, query, k, settings.hnsw_query_search_width))
            recalls[k] = np.mean([tie_aware_recall(vectors, query, rows, kth, k) for query, rows, kth in zip(queries, found, kth_scores)])
            if k == 10:
                hnsw_10_ms = hnsw_ms
        exact_p50, hnsw_p50 = np.percentile(exact_ms, 50), np.percentile(hnsw_10_ms, 50)
        lines.append(
            f"| {size:,} | {build_seconds:.0f} | {exact_p50:.2f} | {hnsw_p50:.2f} | {exact_p50 / hnsw_p50:.0f}x | {recalls[10]:.3f} | {recalls[200]:.3f} |"
        )
        print(lines[-1], flush=True)
        del vectors, index
    return lines + [""]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare HNSW with exact search on the real catalogue and on larger synthetic ones.")
    parser.add_argument("--queries", type=int, default=500)
    parser.add_argument("--scaling-queries", type=int, default=200)
    parser.add_argument("--sizes", type=int, nargs="*", default=[100_000, 300_000, 1_000_000])
    parser.add_argument("--noise", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=0)
    arguments = parser.parse_args()
    lines = [
        "# Approximate nearest neighbour benchmark",
        "",
        "Exact search scores every product. HNSW (Malkov & Yashunin, IEEE TPAMI 2020, arXiv:1603.09320) walks a layered neighbour graph instead. "
        "Recall counts a result as found when its exact score ties the k-th true neighbour, because some products have identical text. "
        "Latency is one query at a time on one CPU thread, as a request is served. Builds use all cores.",
        "",
    ]
    lines += measure_real_catalogue(arguments.queries, arguments.seed)
    print("\n".join(lines), flush=True)
    scaling = measure_scaling(arguments.sizes, arguments.scaling_queries, arguments.noise, arguments.seed)
    report = "\n".join(lines + scaling)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/ann_benchmark.md").write_text(report, encoding="utf-8")
    print("\n".join(scaling))
    print("wrote reports/ann_benchmark.md")


if __name__ == "__main__":
    main()
