import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from similarity.search import SimilaritySearch

RESULT_COLUMNS = ["name", "brand", "price", "gender_age", "child_category"]


def choose_query_rows(product_count: int, query_count: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).choice(product_count, query_count, replace=False)


def describe_product(products: pd.DataFrame, row: int) -> dict:
    product = products.iloc[row]
    return {column: product[column] for column in RESULT_COLUMNS}


def collect_results_for_query(search: SimilaritySearch, query_row: int, num_similar: int) -> tuple[pd.DataFrame, float]:
    started = time.perf_counter()
    explained = search.explain_similar_products(search.products["product_id"].iloc[query_row], num_similar)
    elapsed_ms = (time.perf_counter() - started) * 1000
    return explained, elapsed_ms


def build_result_rows(search: SimilaritySearch, query_row: int, explained: pd.DataFrame, elapsed_ms: float) -> list[dict]:
    query = describe_product(search.products, query_row)
    rows = []
    for rank, (result_row, result) in enumerate(explained.iterrows(), start=1):
        rows.append(
            {
                "query_id": search.products["product_id"].iloc[query_row],
                **{f"query_{column}": value for column, value in query.items()},
                "rank": rank,
                "result_id": result["product_id"],
                **{f"result_{column}": value for column, value in describe_product(search.products, result_row).items()},
                "text": result["text"],
                "image": result["image"],
                "attributes": result["attributes"],
                "fused_score": result["fused_score"],
                "query_ms": elapsed_ms,
            }
        )
    return rows


def summarize_run(table: pd.DataFrame, query_count: int, num_similar: int, short_queries: int, latencies: list[float]) -> str:
    category_known = table["query_child_category"].notna() & table["result_child_category"].notna()
    same_category = (table["query_child_category"] == table["result_child_category"])[category_known].mean()
    both_known = table["query_gender_age"].notna() & table["result_gender_age"].notna()
    same_gender_age = (table["query_gender_age"] == table["result_gender_age"])[both_known].mean()
    same_brand = (table["query_brand"] == table["result_brand"])[table["query_brand"].notna()].mean()
    price_ratio = (table["result_price"] / table["query_price"]).dropna()
    lines = [
        f"# Sample queries: {query_count} random products, top {num_similar} each",
        "",
        "| Measure | Value |",
        "|---|---|",
        f"| Queries | {query_count} |",
        f"| Queries that returned fewer than {num_similar} results | {short_queries} |",
        f"| Same child category (when both known) | {same_category:.3f} |",
        f"| Same gender/age group (when both known) | {same_gender_age:.3f} |",
        f"| Same brand (queries with a brand) | {same_brand:.3f} |",
        f"| Median result price / query price | {price_ratio.median():.2f} |",
        f"| Results within 2x price of the query | {price_ratio.between(0.5, 2).mean():.3f} |",
        f"| Latency p50 / p95 / max (ms) | {np.percentile(latencies, 50):.0f} / {np.percentile(latencies, 95):.0f} / {max(latencies):.0f} |",
        "",
        "The agreement rows are partly circular: category, brand and price are scoring features.",
        "Every result row is in `sample_queries.csv` next to this file.",
    ]
    return "\n".join(lines) + "\n"


def run(query_count: int, num_similar: int, seed: int, output_dir: Path) -> None:
    search = SimilaritySearch.load()
    query_rows = choose_query_rows(len(search.products), query_count, seed)
    all_rows, latencies, short_queries = [], [], 0
    for query_row in query_rows:
        explained, elapsed_ms = collect_results_for_query(search, int(query_row), num_similar)
        latencies.append(elapsed_ms)
        short_queries += len(explained) < num_similar
        all_rows.extend(build_result_rows(search, int(query_row), explained, elapsed_ms))
    table = pd.DataFrame(all_rows)
    output_dir.mkdir(exist_ok=True)
    table.round(4).to_csv(output_dir / "sample_queries.csv", index=False)
    summary = summarize_run(table, query_count, num_similar, short_queries, latencies)
    (output_dir / "sample_queries.md").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--num-similar", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    arguments = parser.parse_args()
    run(arguments.queries, arguments.num_similar, arguments.seed, arguments.output_dir)
