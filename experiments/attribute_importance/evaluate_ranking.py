import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import ndcg_score, roc_auc_score

EXPERIMENT_DIR = Path(__file__).resolve().parent
REPO_DIR = EXPERIMENT_DIR.parents[1]
sys.path.insert(0, str(REPO_DIR / "src"))
sys.path.insert(0, str(EXPERIMENT_DIR))

from similarity.fast_scoring import ScoringArrays, compute_attribute_similarity, fuse_ranks, rank_with_unknown_in_the_middle
from similarity.scoring import AttributeWeights
from similarity.search import SimilaritySearch
from train_attribute_importance import load_labels, precision_at_k_with_ties

RANDOM_REPEATS = 50
METHODS = [
    "text only",
    "image only",
    "attributes, rarity only",
    "attributes, as served",
    "fused, rarity only",
    "fused, as served",
]


def fill_unknown_with_median(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    fill = np.nanmedian(values) if np.isfinite(values).any() else 0.0
    return np.nan_to_num(values, nan=fill)


def push_filtered_to_bottom(values: np.ndarray, kept: np.ndarray) -> np.ndarray:
    return np.where(kept, values, values.min() - 1)


def fuse_as_served(text: np.ndarray, image: np.ndarray, attributes: np.ndarray, k: int) -> np.ndarray:
    signals = {"text": text, "image": image, "attributes": attributes}
    ranks = {name: rank_with_unknown_in_the_middle(values) for name, values in signals.items()}
    return fuse_ranks(signals, ranks, k)


def score_one_query(search: SimilaritySearch, rarity_only: ScoringArrays, query_row: int, candidate_rows: np.ndarray) -> tuple[dict, np.ndarray]:
    settings = search.settings
    kept = search.allowed_candidates_mask(query_row, candidate_rows)
    text = search.text_vectors[candidate_rows] @ search.text_vectors[query_row]
    image = search.image_scores(query_row, candidate_rows)
    if image is None:
        image = np.full(len(candidate_rows), np.nan)
    attributes_rarity = compute_attribute_similarity(rarity_only, query_row, candidate_rows, settings)
    attributes_served = compute_attribute_similarity(search.scoring_arrays, query_row, candidate_rows, settings)
    raw = {
        "text only": text,
        "image only": image,
        "attributes, rarity only": attributes_rarity,
        "attributes, as served": attributes_served,
        "fused, rarity only": fuse_as_served(text, image, attributes_rarity, settings.rank_fusion_k),
        "fused, as served": fuse_as_served(text, image, attributes_served, settings.rank_fusion_k),
    }
    return {name: push_filtered_to_bottom(fill_unknown_with_median(values), kept) for name, values in raw.items()}, kept


def score_all_pairs(search: SimilaritySearch, labels: pd.DataFrame) -> tuple[dict, np.ndarray]:
    rarity_only = ScoringArrays.from_products(search.products, AttributeWeights.from_products(search.products))
    scores = {name: np.zeros(len(labels)) for name in METHODS}
    kept = np.zeros(len(labels), dtype=bool)
    for query_id, positions in labels.groupby("query_id").indices.items():
        query_row = int(search.row_of_product[query_id])
        candidate_rows = search.row_of_product.loc[labels["candidate_id"].iloc[positions]].to_numpy()
        query_scores, query_kept = score_one_query(search, rarity_only, query_row, candidate_rows)
        kept[positions] = query_kept
        for name in METHODS:
            scores[name][positions] = query_scores[name]
    return scores, kept


def evaluate_ranking(scores: np.ndarray, labels: pd.DataFrame) -> dict[str, float]:
    similar, graded = labels["similar"].to_numpy(), labels["score"].to_numpy()
    precision, ndcg = [], []
    for positions in labels.groupby("query_id").indices.values():
        precision.append(precision_at_k_with_ties(scores[positions], similar[positions], 3))
        if graded[positions].max() > 0:
            ndcg.append(ndcg_score([graded[positions]], [scores[positions]], k=5))
    return {"precision@3": np.mean(precision), "NDCG@5": np.mean(ndcg), "pair AUC": roc_auc_score(similar, scores)}


def evaluate_random_order(labels: pd.DataFrame, kept: np.ndarray) -> dict[str, float]:
    generator = np.random.default_rng(0)
    runs = [evaluate_ranking(np.where(kept, generator.random(len(labels)), -1.0), labels) for _ in range(RANDOM_REPEATS)]
    return pd.DataFrame(runs).mean().to_dict()


def main() -> None:
    search = SimilaritySearch.load()
    labels = load_labels()
    scores, kept = score_all_pairs(search, labels)
    results = pd.DataFrame(
        {"random order, filter only": evaluate_random_order(labels, kept), **{name: evaluate_ranking(scores[name], labels) for name in METHODS}}
    ).T
    lines = [
        f"{len(labels)} pairs, {labels['query_id'].nunique()} queries, {labels['similar'].mean():.0%} judged similar",
        f"Gender/age and duplicate filter removes {(~kept).sum()} pairs; {labels['similar'][~kept].mean():.0%} of them were judged similar",
        "Filtered pairs rank last, as in serving. Real MiniLM and CLIP vectors.",
        "'as served' uses importance learned from these same labels, so it is in-sample; 'rarity only' uses no labels.",
        "Pair AUC compares scores across queries, which rank fusion does not support; read it for the single signals only.",
        "",
        results.round(3).to_string(),
    ]
    report = "\n".join(lines) + "\n"
    (EXPERIMENT_DIR / "ranking_results.txt").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
