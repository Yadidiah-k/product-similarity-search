import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from similarity.cleaning import keep_most_complete_row_per_asin, load_raw_products
from similarity.copurchase import find_copurchase_pairs
from similarity.products import prepare_products

REPORT_PATH = Path("reports/feature_analysis.md")
RANDOM_PAIRS_PER_POSITIVE = 5
CLOSE_RATIO = 1.25
SEED = 0

EXACT_FEATURES = {
    "browsenode": ("browsenode", "category score (same browsenode = 1.0)"),
    "child category": ("child_category", "category score (same child category = 0.7)"),
    "brand": ("brand_match_key", "brand score, weight 0.10"),
    "colour": ("color", "colour score, weight 0.10"),
    "colour family": ("color_family", "colour score partial credit (0.5)"),
    "fabric": ("fabric", "fabric score, weight 0.05"),
    "gender/age": ("gender_age", "hard filter before scoring"),
}
NUMERIC_FEATURES = {
    "price": ("price", "price score exp(-|log gap|/0.5), weight 0.15"),
    "weight": ("weight_g", "weight score, only when both known, weight 0.05"),
}


def describe_coverage(products: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, (column, use) in {**EXACT_FEATURES, **NUMERIC_FEATURES}.items():
        values = products[column]
        top_share = values.value_counts(normalize=True).iloc[0] if values.notna().any() else np.nan
        is_numeric = label in NUMERIC_FEATURES
        distinct = "" if is_numeric else f"{values.nunique():,}"
        rows.append([label, f"{values.notna().mean():.1%}", distinct, "" if is_numeric else f"{top_share:.1%}", use])
    return pd.DataFrame(rows, columns=["feature", "products with a value", "distinct values", "most common value share", "used as"])


def sample_random_pairs(queries: np.ndarray, product_count: int, rng: np.random.Generator) -> pd.DataFrame:
    targets = rng.integers(0, product_count, size=len(queries))
    keep = targets != queries
    return pd.DataFrame({"query": queries[keep], "target": targets[keep]})


def sample_same_category_pairs(queries: np.ndarray, products: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    members = products.groupby("child_category").indices
    categories = products["child_category"].to_numpy()
    pairs = []
    for query in queries:
        category = categories[query]
        if not isinstance(category, str) or len(members[category]) < 2:
            continue
        target = rng.choice(members[category])
        if target != query:
            pairs.append((query, target))
    return pd.DataFrame(pairs, columns=["query", "target"])


def exact_match_rate(products: pd.DataFrame, pairs: pd.DataFrame, column: str) -> tuple[float, int]:
    left = products[column].to_numpy(dtype=object)[pairs["query"]]
    right = products[column].to_numpy(dtype=object)[pairs["target"]]
    both_known = pd.notna(left) & pd.notna(right)
    if not both_known.any():
        return np.nan, 0
    return float((left[both_known] == right[both_known]).mean()), int(both_known.sum())


def close_value_rate(products: pd.DataFrame, pairs: pd.DataFrame, column: str) -> tuple[float, int]:
    left = products[column].to_numpy(dtype=float)[pairs["query"]]
    right = products[column].to_numpy(dtype=float)[pairs["target"]]
    both_known = ~np.isnan(left) & ~np.isnan(right)
    if not both_known.any():
        return np.nan, 0
    ratio = np.maximum(left[both_known], right[both_known]) / np.minimum(left[both_known], right[both_known])
    return float((ratio <= CLOSE_RATIO).mean()), int(both_known.sum())


def measure_signal(products: pd.DataFrame, positives: pd.DataFrame, random_pairs: pd.DataFrame, same_category_pairs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    checks = [(label, column, exact_match_rate) for label, (column, _) in EXACT_FEATURES.items()]
    checks += [(f"{label} within 25%", column, close_value_rate) for label, (column, _) in NUMERIC_FEATURES.items()]
    for label, column, rate in checks:
        bought, bought_pairs = rate(products, positives, column)
        anywhere, _ = rate(products, random_pairs, column)
        in_category, _ = rate(products, same_category_pairs, column)
        rows.append([
            label, bought_pairs, f"{bought:.1%}", f"{anywhere:.1%}", f"{bought / anywhere:.1f}x" if anywhere else "",
            f"{in_category:.1%}", f"{bought / in_category:.2f}x" if in_category else "",
        ])
    return pd.DataFrame(rows, columns=[
        "feature matches", "co-purchase pairs with both values", "co-purchased", "random pair", "lift vs random",
        "random pair, same child category", "lift within category",
    ])


def describe_rejected_fields(raw: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    parent = raw["sales_rank_in_parent_category"].map(lambda rank: next(iter(rank)) if isinstance(rank, dict) and rank else None)
    colour_options = raw["colour"].dropna().astype(str)
    names = raw["product_name"].fillna("").str.strip().str.lower()
    keywords = raw["meta_keywords"].fillna("").str.strip().str.lower()
    rows = [
        ("parent category", f"filled for {parent.notna().mean():.0%}; one value ('{parent.value_counts().index[0]}') covers {parent.value_counts(normalize=True).iloc[0]:.0%} of those"),
        ("best seller tag", f"{int((raw['best_seller_tag__y_or_n'] == 'Y').sum())} products marked Y"),
        ("colour column", f"filled for {raw['colour'].notna().mean():.0%}; {colour_options.str.contains('|', regex=False).mean():.0%} of those list several colour options, not the item's colour"),
        ("meta keywords", f"start with the product name for {np.mean([keyword.startswith(name[:30]) for keyword, name in zip(keywords, names)]):.0%} of products"),
        ("raw weight", f"{(raw['weight'].astype(str).str.strip() == '999999999').mean():.0%} hold the placeholder 999999999; real weight left for {products['weight_g'].notna().mean():.0%}"),
        ("discount percentage", f"filled for {raw['discount_percentage'].notna().mean():.0%}; describes a promotion, not the product"),
        ("seller name", f"filled for {raw['seller_name'].notna().mean():.0%}; describes who sells, not what is sold"),
        ("Amazon Prime flag", f"'{raw['amazon_prime__y_or_n'].value_counts().index[0]}' for {raw['amazon_prime__y_or_n'].value_counts(normalize=True).iloc[0]:.0%}; a delivery option"),
    ]
    return pd.DataFrame(rows, columns=["field not used", "why"])


def to_markdown(frame: pd.DataFrame) -> str:
    header = "| " + " | ".join(frame.columns) + " |"
    divider = "|" + "---|" * len(frame.columns)
    body = ["| " + " | ".join("" if pd.isna(value) else str(value) for value in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, divider, *body])


def main() -> None:
    raw = load_raw_products()
    products = prepare_products(raw)
    positives = find_copurchase_pairs(products, raw)
    rng = np.random.default_rng(SEED)
    queries = np.repeat(positives["query"].to_numpy(), RANDOM_PAIRS_PER_POSITIVE)
    random_pairs = sample_random_pairs(queries, len(products), rng)
    same_category_pairs = sample_same_category_pairs(queries, products, rng)

    report = [
        "# Feature analysis",
        "",
        f"{len(products):,} products. Co-purchase pairs come from `other_items_customers_buy`: a listed title counts when it matches exactly one product name. "
        f"That gives {len(positives):,} pairs over {positives['query'].nunique():,} query products. Pairs of near-identical names are excluded.",
        "",
        "Lift compares how often a feature matches in co-purchased pairs with how often it matches in random pairs. "
        "Lift within category repeats that against random pairs from the same child category, so it shows what a feature adds once the product type is already the same.",
        "",
        "## Coverage",
        "",
        to_markdown(describe_coverage(products)),
        "",
        "## Signal against co-purchase",
        "",
        f"Random pairs: {len(random_pairs):,}. Same-category random pairs: {len(same_category_pairs):,}. Price and weight count as matching when within {int((CLOSE_RATIO - 1) * 100)}% of each other.",
        "",
        to_markdown(measure_signal(products, positives, random_pairs, same_category_pairs)),
        "",
        "## Fields not used",
        "",
        to_markdown(describe_rejected_fields(keep_most_complete_row_per_asin(raw), products)),
        "",
    ]
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
