import argparse
import sys
from pathlib import Path

import faiss
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from similarity.config import get_settings


def measure_pool_recall(vectors: np.ndarray, queries: np.ndarray, pool_size: int, search_depths: list[int], neighbours_per_node: int, construction_depth: int) -> list[dict]:
    exact = faiss.IndexFlatIP(vectors.shape[1])
    exact.add(vectors)
    _, true_neighbours = exact.search(queries, pool_size)

    graph = faiss.IndexHNSWFlat(vectors.shape[1], neighbours_per_node, faiss.METRIC_INNER_PRODUCT)
    graph.hnsw.efConstruction = construction_depth
    graph.add(vectors)

    rows = []
    for depth in search_depths:
        graph.hnsw.efSearch = depth
        _, found = graph.search(queries, pool_size)
        overlap = [len(set(found_row[found_row >= 0]) & set(true_row)) / pool_size for found_row, true_row in zip(found, true_neighbours)]
        rows.append({"efSearch": depth, "slots_filled": float((found >= 0).mean()), "recall": float(np.mean(overlap))})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=int, default=1000)
    parser.add_argument("--search-depths", type=int, nargs="+", default=[16, 64, 128, 200, 256, 400])
    args = parser.parse_args()

    settings = get_settings()
    vectors = np.ascontiguousarray(np.load(settings.artifacts_dir / settings.text_embeddings_file), dtype=np.float32)
    query_rows = np.random.default_rng(0).choice(len(vectors), size=min(args.queries, len(vectors)), replace=False)
    rows = measure_pool_recall(
        vectors, vectors[query_rows], settings.candidate_pool_size, args.search_depths,
        settings.hnsw_neighbours_per_node, settings.hnsw_construction_depth,
    )

    lines = [
        "# HNSW recall of the full candidate pool",
        "",
        f"{len(query_rows)} queries, {settings.candidate_pool_size} results requested per query, M={settings.hnsw_neighbours_per_node}, efConstruction={settings.hnsw_construction_depth}.",
        "",
        f"| efSearch | result slots filled | recall@{settings.candidate_pool_size} vs exact |",
        "|---|---|---|",
    ]
    lines += [f"| {row['efSearch']} | {row['slots_filled']:.3f} | {row['recall']:.3f} |" for row in rows]
    report = Path("reports/hnsw_pool_recall.md")
    report.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nSaved {report}")


if __name__ == "__main__":
    main()
