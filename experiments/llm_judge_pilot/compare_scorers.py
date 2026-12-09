import json
import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", message="An input array is constant")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from similarity.cleaning import load_raw_products
from similarity.products import prepare_products

LABELS = HERE / "labels"
RANK_FUSION_K = 60
COMPATIBLE_GROUPS = {
    "women": {"women", "unisex"}, "men": {"men", "unisex"}, "unisex": {"women", "men", "unisex"},
    "boys": {"boys", "kids"}, "girls": {"girls", "kids"}, "baby": {"baby", "kids"}, "kids": {"boys", "girls", "baby", "kids"},
}
CATEGORICAL_FEATURES = {"browsenode": "browsenode", "child category": "child_category", "brand": "brand_match_key", "colour": "color", "colour family": "color_family", "fabric": "fabric"}
NUMERIC_FEATURES = {"price": "price", "weight": "weight_g"}


def read_judge_labels() -> pd.DataFrame:
    def read(name):
        rows = [json.loads(line) for line in open(LABELS / f"claude_judge_{name.lower()}.jsonl", encoding="utf-8")]
        return pd.DataFrame(rows)[["query_id", "candidate_id", "score"]].rename(columns={"score": f"judge_{name.lower()}"})
    labels = read("A").merge(read("B"), on=["query_id", "candidate_id"])
    labels["judge_score"] = (labels["judge_a"] + labels["judge_b"]) / 2
    labels["similar"] = (labels["judge_score"] >= 2).astype(int)
    return labels


def is_known(value) -> bool:
    return value is not None and not pd.isna(value)


def gender_compatible(query_group, candidate_group) -> bool:
    if not is_known(query_group) or not is_known(candidate_group):
        return True
    return candidate_group in COMPATIBLE_GROUPS.get(query_group, {query_group})


def match_signals(query, candidate) -> dict:
    signals = {}
    for label, column in CATEGORICAL_FEATURES.items():
        a, b = query[column], candidate[column]
        signals[label] = (1.0 if a == b else -1.0) if is_known(a) and is_known(b) else 0.0
    for label, column in NUMERIC_FEATURES.items():
        a, b = query[column], candidate[column]
        known = is_known(a) and is_known(b)
        signals[f"{label} known"] = 1.0 if known else 0.0
        signals[f"{label} log gap"] = abs(np.log(a) - np.log(b)) if known else 0.0
    return signals


def hand_set_score(query, candidate) -> float:
    weights = {"category": 0.15, "brand": 0.10, "colour": 0.10, "fabric": 0.05, "price": 0.15, "weight": 0.05}
    scores = {}
    if is_known(query.browsenode) and is_known(candidate.browsenode) and query.browsenode == candidate.browsenode:
        scores["category"] = 1.0
    elif is_known(query.child_category) and is_known(candidate.child_category) and query.child_category == candidate.child_category:
        scores["category"] = 0.7
    elif (is_known(query.browsenode) and is_known(candidate.browsenode)) or (is_known(query.child_category) and is_known(candidate.child_category)):
        scores["category"] = 0.0
    for label, column in [("brand", "brand_match_key"), ("fabric", "fabric")]:
        if is_known(query[column]) and is_known(candidate[column]):
            scores[label] = float(query[column] == candidate[column])
    if is_known(query.color) and is_known(candidate.color):
        same_family = is_known(query.color_family) and query.color_family == candidate.color_family
        scores["colour"] = 1.0 if query.color == candidate.color else (0.5 if same_family else 0.0)
    for label, column in NUMERIC_FEATURES.items():
        if is_known(query[column]) and is_known(candidate[column]):
            scores[label] = float(np.exp(-abs(np.log(query[column]) - np.log(candidate[column])) / 0.5))
    total = sum(weights[name] for name in scores)
    return sum(weights[name] * value for name, value in scores.items()) / total if total else 0.0


def information_of_each_value(products: pd.DataFrame) -> dict:
    return {column: -np.log(products[column].value_counts(normalize=True)) for column in CATEGORICAL_FEATURES.values()}


def rarity_score(query, candidate, information: dict, numeric_weight: float) -> float:
    earned, possible = 0.0, 0.0
    for column in CATEGORICAL_FEATURES.values():
        if is_known(query[column]) and is_known(candidate[column]):
            value_information = information[column].get(query[column], 0.0)
            possible += value_information
            earned += value_information if query[column] == candidate[column] else 0.0
    for column in NUMERIC_FEATURES.values():
        if is_known(query[column]) and is_known(candidate[column]):
            closeness = max(0.0, 1 - abs(np.log(query[column]) - np.log(candidate[column])) / np.log(4))
            possible += numeric_weight
            earned += numeric_weight * closeness
    return earned / possible if possible else 0.0


def rank_fusion_scores(signals: pd.DataFrame) -> np.ndarray:
    fused = np.zeros(len(signals))
    for label in CATEGORICAL_FEATURES:
        if (signals[label] != 0).any():
            fused += 1 / (RANK_FUSION_K + signals[label].rank(ascending=False, method="average").to_numpy())
    for label in NUMERIC_FEATURES:
        known = signals[f"{label} known"] == 1
        if known.any():
            closeness = np.where(known, -signals[f"{label} log gap"], -np.inf)
            fused += 1 / (RANK_FUSION_K + pd.Series(closeness).rank(ascending=False, method="average").to_numpy())
    return fused


def ndcg_at(scores: np.ndarray, gains: np.ndarray, k: int) -> float:
    def dcg(order):
        return sum((2 ** gains[i] - 1) / np.log2(position + 2) for position, i in enumerate(order[:k]))
    ideal = dcg(np.argsort(-gains, kind="stable"))
    return dcg(np.argsort(-scores, kind="stable")) / ideal if ideal else 0.0


def evaluate(pairs: pd.DataFrame, score_column: str) -> dict:
    precision, ndcg, rank_agreement = [], [], []
    for _, group in pairs.groupby("query_id"):
        scores = group[score_column].to_numpy() + np.arange(len(group)) * 1e-12
        top3 = np.argsort(-scores, kind="stable")[:3]
        precision.append(group["similar"].to_numpy()[top3].mean())
        ndcg.append(ndcg_at(scores, group["judge_score"].to_numpy(), 5))
        rank_agreement.append(spearmanr(scores, group["judge_score"]).correlation)
    return {"precision@3": np.mean(precision), "ndcg@5": np.mean(ndcg), "rank agreement": np.nanmean(rank_agreement)}


def leave_one_query_out(pairs: pd.DataFrame, feature_columns: list[str], fit_and_score) -> np.ndarray:
    scores = np.zeros(len(pairs))
    for query_id in pairs["query_id"].unique():
        held_out = (pairs["query_id"] == query_id).to_numpy()
        scores[held_out] = fit_and_score(pairs.loc[~held_out, feature_columns], pairs.loc[~held_out, "similar"], pairs.loc[held_out, feature_columns])
    return scores


def logistic_fit_and_score(train_x, train_y, test_x):
    scaler = StandardScaler().fit(train_x)
    model = LogisticRegression(C=0.5, max_iter=2000).fit(scaler.transform(train_x), train_y)
    return model.decision_function(scaler.transform(test_x))


def lightgbm_fit_and_score(train_x, train_y, test_x):
    model = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.05, num_leaves=4, min_child_samples=5, verbose=-1, random_state=0)
    return model.fit(train_x, train_y).predict_proba(test_x)[:, 1]


def main() -> None:
    products = prepare_products(load_raw_products()).set_index("product_id")
    labels = read_judge_labels()
    labels = labels[[gender_compatible(products.loc[q, "gender_age"], products.loc[c, "gender_age"]) for q, c in zip(labels.query_id, labels.candidate_id)]]
    labels = labels.reset_index(drop=True)

    signals = pd.DataFrame([match_signals(products.loc[q], products.loc[c]) for q, c in zip(labels.query_id, labels.candidate_id)])
    pairs = pd.concat([labels, signals], axis=1)
    feature_columns = list(signals.columns)
    information = information_of_each_value(products.reset_index())
    numeric_weight = float(np.median(np.concatenate([values.to_numpy() for values in information.values()])))

    pairs["hand-set rules"] = [hand_set_score(products.loc[q], products.loc[c]) for q, c in zip(pairs.query_id, pairs.candidate_id)]
    pairs["logistic regression"] = leave_one_query_out(pairs, feature_columns, logistic_fit_and_score)
    pairs["lightgbm"] = leave_one_query_out(pairs, feature_columns, lightgbm_fit_and_score)
    pairs["rarity weighting"] = [rarity_score(products.loc[q], products.loc[c], information, numeric_weight) for q, c in zip(pairs.query_id, pairs.candidate_id)]
    pairs["rank fusion"] = np.concatenate([rank_fusion_scores(group[feature_columns].reset_index(drop=True)) for _, group in pairs.groupby("query_id", sort=False)])
    pairs["random"] = np.random.default_rng(0).random(len(pairs))

    methods = ["random", "hand-set rules", "logistic regression", "lightgbm", "rarity weighting", "rank fusion"]
    table = pd.DataFrame({method: evaluate(pairs, method) for method in methods}).T.round(3)
    best_precision = np.mean([group.nlargest(3, "judge_score")["similar"].mean() for _, group in pairs.groupby("query_id")])
    print(f"{pairs.query_id.nunique()} queries, {len(pairs)} pairs after the gender filter, {pairs.similar.mean():.0%} judged similar")
    print(f"best possible precision@3 in these pools: {best_precision:.3f}\n")
    print(table.to_string())

    scaler = StandardScaler().fit(pairs[feature_columns])
    full_logistic = LogisticRegression(C=0.5, max_iter=2000).fit(scaler.transform(pairs[feature_columns]), pairs["similar"])
    print("\nlogistic weights learned from all 15 queries (per standard deviation):")
    for name, weight in sorted(zip(feature_columns, full_logistic.coef_[0]), key=lambda item: -abs(item[1])):
        print(f"  {name:16s} {weight:+.2f}")
    print("\ninformation per match for a few values (rarity weighting, higher = rarer = stronger evidence):")
    for column, values in [("fabric", ["cotton", "silk", "georgette", "linen"]), ("color", ["black", "white", "navy blue", "maroon"])]:
        print("  " + ", ".join(f"{v}: {information[column].get(v, float('nan')):.1f}" for v in values))


if __name__ == "__main__":
    main()
