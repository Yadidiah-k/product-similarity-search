import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ndcg_score, roc_auc_score
from sklearn.model_selection import GroupKFold

EXPERIMENT_DIR = Path(__file__).resolve().parent
REPO_DIR = EXPERIMENT_DIR.parents[1]
sys.path.insert(0, str(REPO_DIR / "src"))

from similarity.config import get_settings
from similarity.products import load_products
from similarity.scoring import ALL_ATTRIBUTES, AttributeWeights, rarity_points

FOLDS = 5
STRENGTHS = [0.0, 0.5, 1.0]
CHOSEN_STRENGTH = 0.5


def load_labels() -> pd.DataFrame:
    files = sorted((EXPERIMENT_DIR / "labels").glob("judgements_part_*.jsonl"))
    labels = pd.concat([pd.read_json(file, lines=True, dtype={"query_id": str, "candidate_id": str}) for file in files], ignore_index=True)
    if labels.duplicated(["query_id", "candidate_id"]).any():
        raise ValueError("A pair was judged twice")
    return labels[["query_id", "candidate_id", "score", "similar"]].astype({"similar": int})


def pair_points(labels: pd.DataFrame, products: pd.DataFrame, weights: AttributeWeights) -> tuple[pd.DataFrame, pd.DataFrame]:
    settings = get_settings()
    by_id = products.set_index("product_id")
    earned_parts, possible_parts = [], []
    for query_id, rows in labels.groupby("query_id").groups.items():
        candidates = by_id.loc[labels.loc[rows, "candidate_id"]].set_index(pd.Index(rows))
        earned, possible = rarity_points(by_id.loc[query_id], candidates, weights, settings)
        earned_parts.append(earned)
        possible_parts.append(possible)
    return pd.concat(earned_parts).loc[labels.index], pd.concat(possible_parts).loc[labels.index]


def model_inputs(earned: pd.DataFrame, possible: pd.DataFrame) -> pd.DataFrame:
    unknown = (possible == 0).astype(int).add_suffix("_unknown")
    return pd.concat([earned.add_suffix("_earned"), unknown], axis=1)


def learn_importance(inputs: pd.DataFrame, similar: pd.Series) -> dict[str, float]:
    model = LogisticRegression(C=1.0, max_iter=2000).fit(inputs, similar)
    coefficients = dict(zip(inputs.columns, model.coef_[0]))
    raw = {attribute: max(coefficients[f"{attribute}_earned"], 0.0) for attribute in ALL_ATTRIBUTES}
    mean = np.mean(list(raw.values()))
    return {attribute: value / mean for attribute, value in raw.items()}


def shrink(importance: dict[str, float], strength: float) -> dict[str, float]:
    return {attribute: (1 - strength) + strength * value for attribute, value in importance.items()}


def weighted_score(earned: pd.DataFrame, possible: pd.DataFrame, multipliers: dict[str, float]) -> np.ndarray:
    weights = pd.Series(multipliers)[ALL_ATTRIBUTES]
    earned_total = earned.mul(weights).sum(axis=1)
    possible_total = possible.mul(weights).sum(axis=1)
    return (earned_total / possible_total).where(possible_total > 0, 0.5).to_numpy()


def precision_at_k_with_ties(scores: np.ndarray, similar: np.ndarray, k: int) -> float:
    hits, filled = 0.0, 0
    for value in np.unique(scores)[::-1]:
        tied = similar[scores == value]
        taken = min(len(tied), k - filled)
        hits += taken * tied.mean()
        filled += taken
        if filled == k:
            break
    return hits / k


def evaluate(scores: np.ndarray, labels: pd.DataFrame) -> dict[str, float]:
    precision, ndcg = [], []
    for rows in labels.groupby("query_id").indices.values():
        precision.append(precision_at_k_with_ties(scores[rows], labels["similar"].to_numpy()[rows], 3))
        graded = labels["score"].to_numpy()[rows]
        if graded.max() > 0:
            ndcg.append(ndcg_score([graded], [scores[rows]], k=5))
    return {"pair_auc": roc_auc_score(labels["similar"], scores), "precision_at_3": np.mean(precision), "ndcg_at_5": np.mean(ndcg)}


def cross_validated_scores(earned: pd.DataFrame, possible: pd.DataFrame, labels: pd.DataFrame, strength: float) -> np.ndarray:
    inputs = model_inputs(earned, possible)
    scores = np.zeros(len(labels))
    for train, test in GroupKFold(n_splits=FOLDS).split(inputs, labels["similar"], labels["query_id"]):
        importance = learn_importance(inputs.iloc[train], labels["similar"].iloc[train])
        scores[test] = weighted_score(earned.iloc[test], possible.iloc[test], shrink(importance, strength))
    return scores


def main() -> None:
    products = load_products()
    labels = load_labels()
    earned, possible = pair_points(labels, products, AttributeWeights.from_products(products))
    print(f"{len(labels)} pairs, {labels['query_id'].nunique()} queries, {labels['similar'].mean():.0%} judged similar\n")

    results = pd.DataFrame(
        {f"strength {strength}": evaluate(cross_validated_scores(earned, possible, labels, strength), labels) for strength in STRENGTHS}
    ).T
    print(f"Held-out queries ({FOLDS}-fold, split by query). Strength 0 is pure rarity.")
    print(results.round(3).to_string(), "\n")

    importance = learn_importance(model_inputs(earned, possible), labels["similar"])
    table = pd.DataFrame({"learned": importance, f"multiplier at {CHOSEN_STRENGTH}": shrink(importance, CHOSEN_STRENGTH)})
    print("Learned importance (mean 1) and the multiplier used in serving:")
    print(table.round(2).to_string())

    output = {
        "importance": {attribute: round(value, 4) for attribute, value in importance.items()},
        "trained_on": {"pairs": len(labels), "queries": int(labels["query_id"].nunique()), "labels": "LLM judge, see experiments/attribute_importance"},
    }
    path = REPO_DIR / get_settings().attribute_importance_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {path.relative_to(REPO_DIR)}")


if __name__ == "__main__":
    main()
