import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare_scorers as scorers

DATA, LABELS = HERE / "data", HERE / "labels"
EXTERNAL = ["gemini", "gpt6", "grok", "mistral", "perplexity"]
SHIFTED_GPT_QUERIES = {"09a2d083b9f24815bea49ac430c5b3d9", "c643deb4e30bddc891dd3d262785c6b7"}


def load_all_judges() -> pd.DataFrame:
    external = pd.read_csv(LABELS / "external_models.csv")
    scores = external[["query_id", "candidate_id"] + [f"{m}_score" for m in EXTERNAL]].rename(columns={f"{m}_score": m for m in EXTERNAL})
    scores.loc[scores["query_id"].isin(SHIFTED_GPT_QUERIES), "gpt6"] = np.nan
    for name, label in [("A", "claude_a"), ("B", "claude_b")]:
        rows = [json.loads(line) for line in open(LABELS / f"claude_judge_{name.lower()}.jsonl", encoding="utf-8")]
        scores = scores.merge(pd.DataFrame(rows)[["query_id", "candidate_id", "score"]].rename(columns={"score": label}), on=["query_id", "candidate_id"])
    return scores.merge(pd.read_csv(DATA / "candidate_sources.csv"), on=["query_id", "candidate_id"])


def main() -> None:
    judges = ["claude_a", "claude_b"] + EXTERNAL
    scores = load_all_judges()
    print(f"{len(scores)} pairs, {len(judges)} judges (GPT excluded on 20 pairs where its answers were shifted)\n")

    print("== How strict is each judge (mean score, share judged similar)")
    print(pd.DataFrame({j: {"mean score": scores[j].mean(), "similar share": (scores[j].dropna() >= 2).mean()} for j in judges}).T.round(2).to_string())

    print("\n== Agreement between every pair of judges (weighted kappa: 1 = perfect, 0 = chance)")
    kappa = pd.DataFrame(index=judges, columns=judges, dtype=float)
    for a, b in combinations(judges, 2):
        both = scores[[a, b]].dropna()
        kappa.loc[a, b] = kappa.loc[b, a] = cohen_kappa_score(both[a].astype(int), both[b].astype(int), weights="quadratic")
    print(kappa.round(2).fillna("").to_string())

    scores["consensus"] = scores[judges].median(axis=1)
    scores["spread"] = scores[judges].max(axis=1) - scores[judges].min(axis=1)
    agree_with_consensus = {j: ((scores[j] >= 2) == (scores["consensus"] >= 2))[scores[j].notna()].mean() for j in judges}
    print("\n== Each judge vs the 7-judge consensus (agreement on similar yes/no)")
    print("  " + " | ".join(f"{j} {v:.0%}" for j, v in agree_with_consensus.items()))
    print(f"\npairs where all judges agree exactly: {(scores['spread'] == 0).mean():.0%} | spread of 2+ points: {(scores['spread'] >= 2).sum()}")
    print("\nmean consensus score by candidate source:")
    print(scores.groupby("source")["consensus"].mean().round(2).to_string())

    external = pd.read_csv(LABELS / "external_models.csv")
    disputed = scores[scores["spread"] >= 2].merge(external[["query_id", "candidate_id", "query", "candidate"]], on=["query_id", "candidate_id"])
    print("\n== Most disputed pairs")
    for _, row in disputed.iterrows():
        votes = " ".join(f"{j.replace('claude_', 'c')}:{'-' if pd.isna(row[j]) else int(row[j])}" for j in judges)
        print(f"  {row['query'][:38]!r} -> {row['candidate'][:42]!r}\n     {votes}")

    print("\n== Our scorers against different judges (precision@3 / NDCG@5, after the gender filter)")
    products = scorers.prepare_products(scorers.load_raw_products()).set_index("product_id")
    compatible = [scorers.gender_compatible(products.loc[q, "gender_age"], products.loc[c, "gender_age"]) for q, c in zip(scores.query_id, scores.candidate_id)]
    pairs = scores[compatible].reset_index(drop=True)
    signals = pd.DataFrame([scorers.match_signals(products.loc[q], products.loc[c]) for q, c in zip(pairs.query_id, pairs.candidate_id)])
    feature_columns = list(signals.columns)
    pairs = pd.concat([pairs, signals], axis=1)
    information = scorers.information_of_each_value(products.reset_index())
    numeric_weight = float(np.median(np.concatenate([v.to_numpy() for v in information.values()])))
    pairs["hand-set rules"] = [scorers.hand_set_score(products.loc[q], products.loc[c]) for q, c in zip(pairs.query_id, pairs.candidate_id)]
    pairs["rarity weighting"] = [scorers.rarity_score(products.loc[q], products.loc[c], information, numeric_weight) for q, c in zip(pairs.query_id, pairs.candidate_id)]
    pairs["rank fusion"] = np.concatenate([scorers.rank_fusion_scores(g[feature_columns].reset_index(drop=True)) for _, g in pairs.groupby("query_id", sort=False)])
    pairs["random"] = np.random.default_rng(0).random(len(pairs))
    rows = {}
    for label_source in ["consensus", "claude_a", "gemini", "grok", "mistral", "perplexity"]:
        labelled = pairs[pairs[label_source].notna()].copy()
        labelled["judge_score"] = labelled[label_source]
        labelled["similar"] = (labelled[label_source] >= 2).astype(int)
        labelled["logistic regression"] = scorers.leave_one_query_out(labelled.reset_index(drop=True), feature_columns, scorers.logistic_fit_and_score)
        labelled = labelled.reset_index(drop=True)
        for method in ["random", "hand-set rules", "logistic regression", "rarity weighting", "rank fusion"]:
            result = scorers.evaluate(labelled, method)
            rows.setdefault(method, {})[label_source] = f"{result['precision@3']:.2f} / {result['ndcg@5']:.2f}"
    print(pd.DataFrame(rows).T.to_string())


if __name__ == "__main__":
    main()
