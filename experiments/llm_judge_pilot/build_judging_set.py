import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from similarity.cleaning import load_raw_products, keep_most_complete_row_per_asin, brand_match_key, normalize_brand
from similarity.config import Settings
from similarity.products import prepare_products
from similarity.text import split_camel_case

OUT = HERE / "data"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(7)
settings = Settings()
raw_all = load_raw_products()
raw = keep_most_complete_row_per_asin(raw_all)
products = prepare_products(raw_all)
parts = raw.meta_keywords.fillna("").str.split(",")
products["maker"] = parts.map(lambda p: p[-1].strip() if len(p) > 1 else None).values
products["maker_key"] = products["maker"].map(lambda b: brand_match_key(normalize_brand(b, settings)))

eligible = products[products["child_category"].notna() & products["gender_age"].notna()]
top_categories = eligible["child_category"].value_counts().index[:40]
chosen_categories = rng.choice(top_categories, 15, replace=False)
queries = [int(rng.choice(eligible.index[eligible["child_category"] == category])) for category in chosen_categories]

by_category = products.groupby("child_category").indices
by_node = products.groupby("browsenode").indices
by_brand = products.groupby("brand_match_key").indices
name_words = products["name_match_key"].fillna("").str.split().map(set)

def describe(row):
    product = products.loc[row]
    def clean(value):
        return None if value is None or (isinstance(value, float) and np.isnan(value)) or pd.isna(value) else value
    return {
        "name": product["name"],
        "brand": clean(product["brand"]),
        "maker": clean(product["maker"]),
        "category": split_camel_case(product["child_category"]) if isinstance(product["child_category"], str) else None,
        "for": clean(product["gender_age"]),
        "colour": clean(product["color"]),
        "fabric": clean(product["fabric"]),
        "price_inr": clean(product["price"]),
        "weight_g": clean(product["weight_g"]),
    }

def pick(pool, count, exclude):
    pool = [int(x) for x in pool if int(x) not in exclude]
    return [int(x) for x in rng.choice(pool, min(count, len(pool)), replace=False)] if pool else []

tasks, sources = [], {}
for query in queries:
    used = {query}
    picks = []
    for source, pool, count in [
        ("same_child_category", by_category.get(products.loc[query, "child_category"], []), 4),
        ("same_browsenode", by_node.get(products.loc[query, "browsenode"], []), 2),
        ("same_brand", by_brand.get(products.loc[query, "brand_match_key"], []), 1),
    ]:
        for candidate in pick(pool, count, used):
            used.add(candidate); picks.append((candidate, source))
    overlap = name_words.map(lambda words: len(words & name_words[query]))
    overlap[list(used)] = -1
    best = int(overlap.idxmax()); used.add(best); picks.append((best, "most_shared_words"))
    other = products.index[(products["child_category"] != products.loc[query, "child_category"])]
    for candidate in pick(other, 10 - len(picks), used):
        used.add(candidate); picks.append((candidate, "other_category"))
    order = rng.permutation(len(picks))
    candidates = []
    for position in order:
        candidate, source = picks[position]
        candidate_id = products.loc[candidate, "product_id"]
        sources[(products.loc[query, "product_id"], candidate_id)] = source
        candidates.append({"candidate_id": candidate_id, **describe(candidate)})
    tasks.append({"query_id": products.loc[query, "product_id"], "query": describe(query), "candidates": candidates})

with open(OUT / "tasks.jsonl", "w", encoding="utf-8") as handle:
    for task in tasks:
        handle.write(json.dumps(task, ensure_ascii=False, default=float) + "\n")
pd.DataFrame([{"query_id": q, "candidate_id": c, "source": s} for (q, c), s in sources.items()]).to_csv(OUT / "candidate_sources.csv", index=False)
print(len(tasks), "queries,", sum(len(t["candidates"]) for t in tasks), "pairs")
print(pd.Series(list(sources.values())).value_counts().to_dict())
print("query categories:", [t["query"]["category"] for t in tasks])
