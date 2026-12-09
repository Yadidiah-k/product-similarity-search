import dataclasses
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

EXPERIMENT_DIR = Path(__file__).resolve().parent
REPO_DIR = EXPERIMENT_DIR.parents[1]
sys.path.insert(0, str(REPO_DIR / "src"))
sys.path.insert(0, str(REPO_DIR / "experiments" / "attribute_importance"))

from evaluate_ranking import evaluate_ranking, fill_unknown_with_median, push_filtered_to_bottom
from similarity.embeddings import embed_texts, load_text_model
from similarity.index import build_text_index
from similarity.scoring import AttributeWeights, attribute_similarity, rank_with_unknown_in_the_middle
from similarity.search import SimilaritySearch, gender_age_is_compatible
from similarity.text import split_camel_case
from train_attribute_importance import load_labels

ATTRIBUTE_VOTE_WEIGHTS = [1, 1.5, 2, 3, 4, 6, 10]
FOLDS = 5
SAMPLE_QUERIES = 100
TOP_K = 10


def embedding_text_with_brand(products: pd.DataFrame) -> list[str]:
    category_words = products["child_category"].fillna("").map(split_camel_case)
    return (products["name"] + ". " + products["brand"].fillna("") + ". " + category_words).str.strip(" .").tolist()


def collect_signals(search: SimilaritySearch, labels: pd.DataFrame, text_vectors: np.ndarray, rarity_only: AttributeWeights) -> list[dict]:
    products, settings = search.products, search.settings
    signals = []
    for query_id, positions in labels.groupby("query_id").indices.items():
        query_row = int(search.row_of_product[query_id])
        rows = search.row_of_product.loc[labels["candidate_id"].iloc[positions]].to_numpy()
        query, candidates = products.iloc[query_row], products.iloc[rows]
        kept = (
            gender_age_is_compatible(query["gender_age"], candidates["gender_age"]).to_numpy()
            & (candidates["duplicate_group"] != query["duplicate_group"]).to_numpy()
        )
        signals.append(
            {
                "positions": positions,
                "kept": kept,
                "text": text_vectors[rows] @ text_vectors[query_row],
                "image": search.image_scores(query_row, rows),
                "attributes, as served": attribute_similarity(query, candidates, search.attribute_weights, settings).to_numpy(),
                "attributes, rarity only": attribute_similarity(query, candidates, rarity_only, settings).to_numpy(),
            }
        )
    return signals


def weighted_rank_fusion(signal: dict, attribute_key: str, attribute_weight: float, k: int) -> np.ndarray:
    votes = pd.DataFrame({"text": signal["text"], "image": signal["image"], "attributes": signal[attribute_key]})
    weights = {"text": 1.0, "image": 1.0, "attributes": attribute_weight}
    fused = sum(weights[name] / (k + rank_with_unknown_in_the_middle(votes[name])) for name in votes if votes[name].notna().any())
    return push_filtered_to_bottom(fill_unknown_with_median(np.asarray(fused)), signal["kept"])


def text_only_ranking(signal: dict) -> np.ndarray:
    return push_filtered_to_bottom(fill_unknown_with_median(signal["text"]), signal["kept"])


def assemble_scores(signals: list[dict], label_count: int, rank_one_query) -> np.ndarray:
    scores = np.zeros(label_count)
    for signal in signals:
        scores[signal["positions"]] = rank_one_query(signal)
    return scores


def format_metrics(scores: np.ndarray, labels: pd.DataFrame) -> str:
    result = evaluate_ranking(scores, labels)
    return f"{result['precision@3']:.3f} / {result['NDCG@5']:.3f}"


def choose_weight_on_other_folds(grid: dict[float, np.ndarray], labels: pd.DataFrame) -> tuple[np.ndarray, list[float]]:
    held_out = np.zeros(len(labels))
    chosen = []
    for train, test in GroupKFold(n_splits=FOLDS).split(labels, groups=labels["query_id"]):
        training_labels = labels.iloc[train].reset_index(drop=True)

        def training_quality(weight: float) -> tuple[float, float]:
            result = evaluate_ranking(grid[weight][train], training_labels)
            return result["precision@3"], result["NDCG@5"]

        best = max(grid, key=training_quality)
        chosen.append(best)
        held_out[test] = grid[best][test]
    return held_out, chosen


def report_weighted_fusion(signals: list[dict], labels: pd.DataFrame, k: int) -> list[str]:
    lines = ["1. Weighted rank fusion: attributes vote weight w, text and image weight 1. precision@3 / NDCG@5", ""]
    for attribute_key in ("attributes, rarity only", "attributes, as served"):
        grid = {
            weight: assemble_scores(signals, len(labels), lambda signal, weight=weight: weighted_rank_fusion(signal, attribute_key, weight, k))
            for weight in ATTRIBUTE_VOTE_WEIGHTS
        }
        held_out, chosen = choose_weight_on_other_folds(grid, labels)
        lines.append(f"[{attribute_key}]")
        lines.append("  " + "  ".join(f"w={weight}: {format_metrics(scores, labels)}" for weight, scores in grid.items()))
        lines.append(f"  equal votes: {format_metrics(grid[1], labels)}   weight chosen on other folds {chosen}: {format_metrics(held_out, labels)}")
        lines.append("")
    return lines


def report_brand_in_text(with_brand: list[dict], without_brand: list[dict], labels: pd.DataFrame, k: int) -> list[str]:
    lines = ["2. Brand in the embedding text. precision@3 / NDCG@5", ""]
    for name, signals in (("with brand", with_brand), ("without brand", without_brand)):
        text_only = assemble_scores(signals, len(labels), text_only_ranking)
        fused_rarity = assemble_scores(signals, len(labels), lambda signal: weighted_rank_fusion(signal, "attributes, rarity only", 1, k))
        fused_served = assemble_scores(signals, len(labels), lambda signal: weighted_rank_fusion(signal, "attributes, as served", 1, k))
        lines.append(
            f"  {name:14} text only {format_metrics(text_only, labels)}   fused, rarity only {format_metrics(fused_rarity, labels)}"
            f"   fused, as served {format_metrics(fused_served, labels)}"
        )
    return lines + [""]


def run_sample_queries(search: SimilaritySearch, query_rows: np.ndarray) -> tuple[dict, list[float]]:
    results, latencies = {}, []
    for row in query_rows:
        started = time.perf_counter()
        results[row] = search.find_similar_products(search.products["product_id"].iloc[row], TOP_K)
        latencies.append((time.perf_counter() - started) * 1000)
    return results, latencies


def describe_brand_clustering(products: pd.DataFrame, results: dict) -> str:
    by_id = products.set_index("product_id")
    first_same, shares, all_same, branded = 0, [], 0, 0
    same_category = []
    for row, ids in results.items():
        result_categories = by_id.loc[ids, "child_category"]
        if pd.notna(products["child_category"].iloc[row]):
            same_category.extend((result_categories[result_categories.notna()] == products["child_category"].iloc[row]).tolist())
        brand = products["brand_match_key"].iloc[row]
        if pd.isna(brand):
            continue
        same = (by_id.loc[ids, "brand_match_key"] == brand).to_numpy()
        branded += 1
        first_same += same[0]
        shares.append(same.mean())
        all_same += same.all()
    return (
        f"#1 same brand {first_same / branded:.2f}, same-brand share of top {TOP_K} {np.mean(shares):.2f}, "
        f"all {TOP_K} same brand {all_same} of {branded} branded queries, same child category {np.mean(same_category):.3f}"
    )


def top_k_overlap(first: dict, second: dict) -> float:
    return float(np.mean([len(set(first[row]) & set(second[row])) / TOP_K for row in first]))


def main() -> None:
    search = SimilaritySearch.load()
    products, settings = search.products, search.settings
    labels = load_labels()
    rarity_only = AttributeWeights.from_products(products)

    brand_vectors = embed_texts(embedding_text_with_brand(products), load_text_model(settings.text_model_name), settings.embedding_batch_size)
    with_brand = collect_signals(search, labels, brand_vectors, rarity_only)
    without_brand = collect_signals(search, labels, search.text_vectors, rarity_only)

    lines = [
        f"{len(labels)} judged pairs, {labels['query_id'].nunique()} queries. Served search: name and category in the embedding text, pool 200, equal votes.",
        "",
    ]
    lines += report_weighted_fusion(without_brand, labels, settings.rank_fusion_k)
    lines += report_brand_in_text(with_brand, without_brand, labels, settings.rank_fusion_k)

    query_rows = np.random.default_rng(0).choice(len(products), SAMPLE_QUERIES, replace=False)
    brand_search = dataclasses.replace(search, text_vectors=brand_vectors, text_index=build_text_index(brand_vectors, settings))
    pool_400_search = dataclasses.replace(search, settings=settings.model_copy(update={"candidate_pool_size": 400}))
    served, served_ms = run_sample_queries(search, query_rows)
    branded, _ = run_sample_queries(brand_search, query_rows)
    pool_400, pool_400_ms = run_sample_queries(pool_400_search, query_rows)
    lines += [
        f"Brand clustering on {SAMPLE_QUERIES} random queries, top {TOP_K}:",
        f"  with brand:    {describe_brand_clustering(products, branded)}",
        f"  without brand: {describe_brand_clustering(products, served)}",
        f"  top-{TOP_K} overlap between the two: {top_k_overlap(served, branded):.2f}",
        "",
        "3. Candidate pool 400 against 200 (the judged pools are fixed, so no labels cover this)",
        "",
        f"  pool 400: {describe_brand_clustering(products, pool_400)}",
        f"  top-{TOP_K} overlap with pool 200 {top_k_overlap(served, pool_400):.2f}, median latency {np.median(served_ms):.0f} ms -> {np.median(pool_400_ms):.0f} ms",
    ]
    report = "\n".join(lines) + "\n"
    (EXPERIMENT_DIR / "results.txt").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
