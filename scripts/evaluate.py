import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from similarity.config import get_settings
from similarity.search import SimilaritySearcher
from similarity.copurchase import collect_target_positions
from similarity.evaluation import (
    build_inspection_table,
    build_searcher_variants,
    evaluate_searcher,
    measure_list_overlap,
    render_evaluation_report,
    sample_queries_across_categories,
    sample_random_queries,
)


def run_evaluation(metric_queries: int, inspect_queries: int, top_k: int, seed: int) -> None:
    settings = get_settings()
    base = SimilaritySearcher.from_artifacts(settings)
    products = base.products
    targets = collect_target_positions(products)
    variants = build_searcher_variants(base)
    metric_positions = sample_random_queries(products, metric_queries, seed)
    metrics = {name: evaluate_searcher(searcher, metric_positions, top_k, targets) for name, searcher in variants.items()}

    default_searcher = variants["weighted + image (default)"]
    inspect_positions = sample_queries_across_categories(products, inspect_queries, seed)
    inspection = [
        (f"Query: {products['name'].iloc[query]} | {products['brand'].iloc[query]} | price {products['price'].iloc[query]}", build_inspection_table(default_searcher, query, top_k))
        for query in inspect_positions
    ]
    overlap = measure_list_overlap(default_searcher, variants["weighted + image, exact retrieval"], metric_positions, top_k)
    overlap_line = f"Top-{top_k} overlap between HNSW and exact retrieval (default scoring, {metric_queries} queries): {overlap:.3f}"
    report = render_evaluation_report(metrics, inspection) + "\n\n" + overlap_line + "\n"
    Path("reports").mkdir(exist_ok=True)
    Path(f"reports/evaluation_{metric_queries}q.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"Wrote reports/evaluation_{metric_queries}q.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--metric-queries", type=int, default=100)
    parser.add_argument("--inspect-queries", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    arguments = parser.parse_args()
    run_evaluation(arguments.metric_queries, arguments.inspect_queries, arguments.top_k, arguments.seed)
