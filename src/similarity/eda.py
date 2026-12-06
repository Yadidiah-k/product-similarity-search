"""Exploratory data analysis (EDA) of the raw Amazon Fashion dump.

EDA = looking at the data before modelling it, so every design decision
rests on measured facts instead of guesses.

Rules for this module:
  * Facts only. Every number comes from counting or summarising the data.
    No thresholds are tuned here and nothing is modelled or predicted.
  * Each section is one small function that takes the raw table and returns
    a dict of {table title: DataFrame}. That keeps sections testable.
  * `build_report` runs all sections and renders Markdown, which
    `scripts/run_eda.py` writes to reports/eda_report.md.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from similarity.data import (
    extract_color,
    first_category,
    normalize_brand,
    parse_price,
    parse_review_count,
    parse_weight_grams,
)

Tables = dict[str, pd.DataFrame]

_STARS_RE = re.compile(r"^\s*([\d.]+)\s+out of 5 stars")
_ASIN_IN_URL_RE = re.compile(r"/dp/([A-Z0-9]{10})")
_PCT = 1  # decimals for percentages
_WEIGHT_FORM = r"^\s*[\d.,]+\s*[A-Za-z]+\s*$"


def _pct(part: float, whole: float) -> float:
    return round(100 * part / whole, _PCT) if whole else float("nan")


def _kv(rows: list[tuple[str, object]]) -> pd.DataFrame:
    """Two-column 'metric / value' table."""
    return pd.DataFrame(rows, columns=["metric", "value"])


def _describe(s: pd.Series) -> pd.DataFrame:
    """count, mean, std, min, selected percentiles, max, skewness."""
    q = s.quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    rows = [
        ("count", int(s.count())), ("mean", s.mean()), ("std", s.std()),
        ("min", s.min()),
        *[(f"p{int(k * 100)}", v) for k, v in q.items()],
        ("max", s.max()), ("skewness", s.skew()),
    ]
    return _kv([(m, round(float(v), 3)) for m, v in rows])


# ---------- sections ----------

def overview(raw: pd.DataFrame) -> Tables:
    """Shape, and for every column: type, missing, empty strings, unique values."""
    n = len(raw)
    rows = []
    for c in raw.columns:
        s = raw[c]
        as_str = s.astype(str)
        rows.append({
            "column": c,
            "non_null": int(s.notna().sum()),
            "missing_%": _pct(s.isna().sum(), n),
            "empty_string": int((as_str.str.strip() == "").sum()),
            "unique": int(as_str[s.notna()].nunique()),
            "python_type": Counter(type(v).__name__ for v in s.dropna().head(1000)).most_common(1)[0][0]
            if s.notna().any() else "-",
        })
    return {
        "Shape": _kv([("rows", n), ("columns", raw.shape[1])]),
        "Columns": pd.DataFrame(rows),
    }


def identity(raw: pd.DataFrame) -> Tables:
    """Keys and duplicates: can a product be identified uniquely?"""
    n = len(raw)
    dup_mask = raw["asin"].duplicated(keep=False)
    groups = raw[dup_mask].groupby("asin")
    sizes = groups.size()

    # In duplicated ASIN groups, which columns still differ between the copies?
    # Dict/list cells are turned into strings so they can be compared.
    cmp_cols = [c for c in raw.columns if c not in ("uniq_id", "crawl_timestamp", "asin")]
    as_text = raw.loc[dup_mask, ["asin", *cmp_cols]].astype(str)
    differing = {c: int((as_text.groupby("asin")[c].nunique() > 1).sum()) for c in cmp_cols}
    differing = {c: v for c, v in differing.items() if v}

    url_asin = raw["product_url"].str.extract(_ASIN_IN_URL_RE)[0]
    detail_asin = raw["product_details__k_v_pairs"].map(
        lambda d: d.get("ASIN") if isinstance(d, dict) else None
    )
    crawl = pd.to_datetime(raw["crawl_timestamp"], utc=True)
    return {
        "Keys": _kv([
            ("unique uniq_id", raw["uniq_id"].nunique()),
            ("unique asin", raw["asin"].nunique()),
            ("asin values appearing more than once", int((sizes > 1).sum())),
            ("rows belonging to a repeated asin", int(dup_mask.sum())),
            ("rows left after de-duplicating by asin", raw["asin"].nunique()),
            ("largest group size for one asin", int(sizes.max())),
            ("asin column equals ASIN in product_url (%)", _pct((url_asin == raw["asin"]).sum(), n)),
            ("asin column equals ASIN in product_details (% of rows that have it)",
             _pct((detail_asin == raw["asin"]).sum(), detail_asin.notna().sum())),
            ("crawl_timestamp earliest", str(crawl.min())),
            ("crawl_timestamp latest", str(crawl.max())),
        ]),
        "Columns that differ between copies of the same asin (number of asin groups)":
            pd.DataFrame(sorted(differing.items(), key=lambda kv: -kv[1]), columns=["column", "groups_that_differ"]),
    }


def text_fields(raw: pd.DataFrame) -> Tables:
    """product_name and meta_keywords: length, repetition, characters."""
    names = raw["product_name"].fillna("").astype(str).str.strip()
    counts = names.value_counts()
    repeated = counts[counts > 1]
    top = repeated.head(10).rename_axis("product_name").reset_index(name="rows")
    return {
        "Product name": _kv([
            ("empty names", int((names == "").sum())),
            ("unique names", int(names.nunique())),
            ("names used by more than one row", int(len(repeated))),
            ("rows whose name is shared with another row", int(repeated.sum())),
            ("name length in characters: median", float(names.str.len().median())),
            ("name length in characters: max", int(names.str.len().max())),
            ("name length in words: median", float(names.str.split().str.len().median())),
            ("names with non-ASCII characters", int(names.map(lambda s: not s.isascii()).sum())),
            ("meta_keywords identical to product_name", int((raw["meta_keywords"] == raw["product_name"]).sum())),
            ("meta_keywords starts with product_name", int(
                pd.Series([str(k).startswith(str(p)) for k, p in zip(raw["meta_keywords"], raw["product_name"])]).sum())),
        ]),
        "Most repeated product names": top,
    }


def brand(raw: pd.DataFrame) -> Tables:
    n = len(raw)
    present = raw["brand"].dropna().astype(str)
    lowered = present.str.lower().str.strip()
    informative = raw["brand"].map(normalize_brand).dropna()
    counts = informative.value_counts()
    squashed = informative.str.replace(r"[^a-z0-9]", "", regex=True)
    merged_away = informative.nunique() - squashed.nunique()
    return {
        "Brand coverage": _kv([
            ("brand present", int(present.size)),
            ("brand present (%)", _pct(present.size, n)),
            ("brand value is 'generic'", int((lowered == "generic").sum())),
            ("informative brand (present and not generic/unbranded/na/none)", int(informative.size)),
            ("informative brand (%)", _pct(informative.size, n)),
            ("distinct informative brands", int(informative.nunique())),
            ("brands that appear on exactly one row", int((counts == 1).sum())),
            ("brands on exactly one row (% of distinct brands)", _pct((counts == 1).sum(), len(counts))),
            ("distinct brands left after removing spaces/punctuation", int(squashed.nunique())),
            ("brand spellings merged by that rule", int(merged_away)),
            ("rows covered by the 100 largest brands (%)", _pct(counts.head(100).sum(), informative.size)),
        ]),
        "Top 15 brands": counts.head(15).rename_axis("brand").reset_index(name="rows"),
    }


def price(raw: pd.DataFrame) -> Tables:
    n = len(raw)
    p = raw["sales_price"].map(parse_price)
    valid = p.dropna()
    logp = np.log(valid)
    disc = raw["discount_percentage"].dropna().astype(str).str.rstrip("%").astype(float)
    return {
        "Price coverage": _kv([
            ("sales_price present", int(raw["sales_price"].notna().sum())),
            ("parsed to a positive number", int(valid.size)),
            ("parsed (%)", _pct(valid.size, n)),
            ("present but not a positive number", int(raw["sales_price"].notna().sum() - valid.size)),
            ("price <= 100", int((valid <= 100).sum())),
            ("price >= 5000", int((valid >= 5000).sum())),
            ("discount_percentage present", int(disc.size)),
        ]),
        "Price (INR) summary": _describe(valid),
        "log(price) summary": _describe(logp),
        "Discount percentage summary": _describe(disc),
    }


def weight(raw: pd.DataFrame) -> Tables:
    n = len(raw)
    w = raw["weight"].astype(str)
    sentinel = w.str.strip() == "999999999"
    unit = w[~sentinel].str.extract(r"([A-Za-z]+)\s*$")[0].str.lower().fillna("(none)")
    parsed = raw["weight"].map(parse_weight_grams)
    in_g = w[~sentinel].str.extract(r"^\s*([\d.,]+)\s*g\s*$", flags=re.IGNORECASE)[0].dropna()
    grams = pd.to_numeric(in_g.str.replace(",", ""), errors="coerce")
    item_w = raw["product_details__k_v_pairs"].map(
        lambda d: d.get("Item_Weight") if isinstance(d, dict) else None
    )
    item_unit = item_w.dropna().astype(str).str.extract(r"([A-Za-z]+)\s*$")[0].str.lower().value_counts()
    both = item_w.notna() & ~sentinel
    return {
        "Weight column": _kv([
            ("placeholder 999999999", int(sentinel.sum())),
            ("placeholder (%)", _pct(sentinel.sum(), n)),
            ("real-looking value (not placeholder)", int((~sentinel).sum())),
            ("parsed to grams within 1-10,000 g (current rule)", int(parsed.notna().sum())),
            ("value in grams: min", float(grams.min())),
            ("value in grams: max", float(grams.max())),
            ("non-placeholder values not in 'number unit' form", int((~w[~sentinel].str.match(_WEIGHT_FORM)).sum())),
            ("rows with exactly 4.54 g", int((grams == 4.54).sum())),
            ("rows with exactly 9.07 g", int((grams == 9.07).sum())),
            ("rows with exactly 4540 g", int((grams == 4540).sum())),
            ("rows below 20 g", int((grams < 20).sum())),
            ("rows above 3000 g", int((grams > 3000).sum())),
        ]),
        "Units in the weight column (non-placeholder rows)": unit.value_counts().rename_axis("unit").reset_index(name="rows"),
        "Most common weight values": w[~sentinel].value_counts().head(10).rename_axis("value").reset_index(name="rows"),
        "Item_Weight inside product_details": _kv([
            ("rows that have Item_Weight", int(item_w.notna().sum())),
            ("of those, rows where weight column is the placeholder", int((item_w.notna() & sentinel).sum())),
            ("rows with both a real weight and Item_Weight", int(both.sum())),
            *[(f"Item_Weight unit '{u}'", int(c)) for u, c in item_unit.items()],
        ]),
    }


def ratings(raw: pd.DataFrame) -> Tables:
    n = len(raw)
    r = pd.to_numeric(raw["rating"], errors="coerce")
    details = raw["product_details__k_v_pairs"]
    text = details.map(lambda d: d.get("Customer_Reviews") if isinstance(d, dict) else None)
    count = details.map(parse_review_count)
    stars = text.dropna().astype(str).str.extract(_STARS_RE)[0].astype(float).reindex(raw.index)
    col_count = pd.to_numeric(raw["no__of_reviews"], errors="coerce")

    reviewed = count > 0
    bucket = pd.cut(count[reviewed], [0, 1, 2, 5, 10, 50, 10_000_000],
                    labels=["1", "2", "3-5", "6-10", "11-50", "51+"])
    diff = (r - stars).abs()
    by_bucket = pd.DataFrame({
        "products": bucket.value_counts().sort_index(),
        "rating_differs_from_review_text_%": [
            _pct((diff[reviewed][bucket == b] > 1e-9).sum(), (bucket == b).sum()) for b in bucket.cat.categories
        ],
        "mean_abs_difference": [round(float(diff[reviewed][bucket == b].mean()), 3) for b in bucket.cat.categories],
    }).rename_axis("review_count").reset_index()

    one_review = (count == 1) & stars.notna()
    both_counts = col_count.notna() & reviewed
    return {
        "Rating field": _kv([
            ("rating is numeric", int(r.notna().sum())),
            ("rating non-numeric or missing", int(r.isna().sum())),
            ("rating min", float(r.min())), ("rating max", float(r.max())),
            ("rating mean", round(float(r.mean()), 3)),
            ("rating median", float(r.median())),
            ("rows with rating == 5.0", int((r == 5.0).sum())),
            ("distinct rating values", int(r.nunique())),
        ]),
        "Rating distribution (top 12 values)": r.value_counts().head(12).sort_index().rename_axis("rating").reset_index(name="rows"),
        "Review text (product_details.Customer_Reviews)": _kv([
            ("rows with review text", int(text.notna().sum())),
            ("rows with parsed review count > 0", int(reviewed.sum())),
            ("rows with parsed review count == 0", int((count == 0).sum())),
            ("rows with rating but review count == 0", int(((count == 0) & r.notna()).sum())),
            ("review count median (reviewed rows)", float(count[reviewed].median())),
            ("review count max", int(count.max())),
            ("rows with exactly 1 review", int((count == 1).sum())),
            ("review text stars: whole numbers when count == 1 (%)",
             _pct(((stars[one_review] % 1) == 0).sum(), one_review.sum())),
            ("rating field: non-whole values when count == 1 (%)",
             _pct(((r[one_review] % 1) != 0).sum(), one_review.sum())),
            ("reviewed rows where rating differs from review-text stars (%)",
             _pct((diff[reviewed] > 1e-9).sum(), reviewed.sum())),
        ]),
        "Rating vs review text, by review count": by_bucket,
        "no__of_reviews column": _kv([
            ("rows with a value", int(col_count.notna().sum())),
            ("rows with a value and a parsed review count > 0", int(both_counts.sum())),
            ("of those, equal to parsed review count", int((col_count[both_counts] == count[both_counts]).sum())),
            ("max value", float(col_count.max())),
        ]),
    }


def categories(raw: pd.DataFrame) -> Tables:
    n = len(raw)
    node = raw["browsenode"].dropna().astype(str)
    node_counts = node.value_counts()
    child = raw["sales_rank_in_child_category"].map(first_category)
    parent = raw["sales_rank_in_parent_category"].map(first_category)
    pair = pd.DataFrame({"node": raw["browsenode"], "child": child}).dropna()
    child_per_node = pair.groupby("node")["child"].nunique()
    node_per_child = pair.groupby("child")["node"].nunique()
    child_counts = child.value_counts()
    return {
        "Category coverage": _kv([
            ("browsenode present", int(node.size)),
            ("browsenode present (%)", _pct(node.size, n)),
            ("distinct browsenodes", int(node.nunique())),
            ("browsenodes with exactly one row", int((node_counts == 1).sum())),
            ("rows in the 10 largest browsenodes (%)", _pct(node_counts.head(10).sum(), node.size)),
            ("child category present", int(child.notna().sum())),
            ("child category present (%)", _pct(child.notna().sum(), n)),
            ("distinct child categories", int(child.nunique())),
            ("parent category present", int(parent.notna().sum())),
            ("distinct parent categories", int(parent.nunique())),
            ("rows with a browsenode but no child category", int((raw["browsenode"].notna() & child.isna()).sum())),
            ("rows with a child category but no browsenode", int((raw["browsenode"].isna() & child.notna()).sum())),
            ("rows with neither", int((raw["browsenode"].isna() & child.isna()).sum())),
            ("browsenodes mapping to more than one child category", int((child_per_node > 1).sum())),
            ("child categories mapping to more than one browsenode", int((node_per_child > 1).sum())),
        ]),
        "Parent categories": parent.value_counts().rename_axis("parent_category").reset_index(name="rows"),
        "Top 15 child categories": child_counts.head(15).rename_axis("child_category").reset_index(name="rows"),
        "Top 10 browsenodes": node_counts.head(10).rename_axis("browsenode").reset_index(name="rows"),
    }


def colour(raw: pd.DataFrame) -> Tables:
    n = len(raw)
    col = raw["colour"].dropna().astype(str)
    from_name = raw["product_name"].map(extract_color)
    options = raw["colour"].map(lambda v: [o.strip().lower() for o in v.split("|")] if isinstance(v, str) else None)
    n_options = options.dropna().map(len)
    both = raw["colour"].notna() & from_name.notna()
    return {
        "Colour": _kv([
            ("'colour' column present", int(col.size)),
            ("'colour' column present (%)", _pct(col.size, n)),
            ("'colour' column: options per row, median", float(n_options.median())),
            ("'colour' column: options per row, max", int(n_options.max())),
            ("'colour' column: rows with exactly one option", int((n_options == 1).sum())),
            ("distinct 'colour' strings", int(col.nunique())),
            ("colour found in product name by the current word list", int(from_name.notna().sum())),
            ("colour found in product name (%)", _pct(from_name.notna().sum(), n)),
            ("either source has a colour", int((raw["colour"].notna() | from_name.notna()).sum())),
            ("either source has a colour (%)", _pct((raw["colour"].notna() | from_name.notna()).sum(), n)),
            ("rows where both sources have a colour", int(both.sum())),
            ("of those, name colour is one of the 'colour' options",
             int(sum(c in o for c, o in zip(from_name[both], options[both])))),
        ]),
        "Most common name-extracted colours": from_name.value_counts().head(12).rename_axis("colour").reset_index(name="rows"),
        "Most common 'colour' column strings": col.value_counts().head(8).rename_axis("colour").reset_index(name="rows"),
    }


def images(raw: pd.DataFrame) -> Tables:
    n = len(raw)
    per = raw["medium"].map(lambda s: len(s.split("|")) if isinstance(s, str) and s.strip() else 0)
    hosts = raw["medium"].dropna().map(lambda s: re.sub(r"^https?://([^/]+)/.*", r"\1", s.split("|")[0]))
    return {
        "Images": _kv([
            ("rows with medium image url", int((per > 0).sum())),
            ("rows with no medium image url", int((per == 0).sum())),
            ("rows with large image url", int(raw["large"].notna().sum())),
            ("images per product: median", float(per[per > 0].median())),
            ("images per product: max", int(per.max())),
            ("distinct first-image urls", int(raw["medium"].dropna().map(lambda s: s.split("|")[0]).nunique())),
            *[(f"host {h}", int(c)) for h, c in hosts.value_counts().head(3).items()],
        ]),
    }


def commerce_fields(raw: pd.DataFrame) -> Tables:
    n = len(raw)
    rows = [
        ("amazon_prime = Y", int((raw["amazon_prime__y_or_n"] == "Y").sum())),
        ("best_seller_tag = Y", int((raw["best_seller_tag__y_or_n"] == "Y").sum())),
        ("delivery_type = fulfilled_by_amazon", int((raw["delivery_type"] == "fulfilled_by_amazon").sum())),
        ("seller_name present", int(raw["seller_name"].notna().sum())),
        ("distinct sellers", int(raw["seller_name"].nunique())),
        ("left_in_stock present", int(raw["left_in_stock"].notna().sum())),
        ("no__of_offers present", int(raw["no__of_offers"].notna().sum())),
        ("technical_details present", int(raw["technical_details__k_v_pairs"].notna().sum())),
        ("formats___editions present (book field)", int(raw["formats___editions"].notna().sum())),
        ("name_of_author_for_books present (book field)", int(raw["name_of_author_for_books"].notna().sum())),
    ]
    keys: Counter = Counter()
    for d in raw["product_details__k_v_pairs"].dropna():
        if isinstance(d, dict):
            keys.update(d.keys())
    tech: Counter = Counter()
    for d in raw["technical_details__k_v_pairs"].dropna():
        if isinstance(d, dict):
            tech.update(d.keys())
    return {
        "Commerce and metadata fields": _kv(rows),
        "product_details keys": pd.DataFrame(keys.most_common(12), columns=["key", "rows"]),
        "technical_details keys": pd.DataFrame(tech.most_common(10), columns=["key", "rows"]),
    }


def dates(raw: pd.DataFrame) -> Tables:
    first = raw["product_details__k_v_pairs"].map(
        lambda d: d.get("Date_first_available_at_Amazon_in") if isinstance(d, dict) else None
    )
    parsed = pd.to_datetime(first, format="%d %B %Y", errors="coerce")
    return {
        "Date first available at Amazon.in": _kv([
            ("rows with a date string", int(first.notna().sum())),
            ("parsed", int(parsed.notna().sum())),
            ("earliest", str(parsed.min().date())),
            ("latest", str(parsed.max().date())),
            ("median", str(parsed.median().date())),
        ]),
    }


# Keyword families for facts about what product names/categories contain.
# Word-boundary regexes: "men" must not match inside "women".
GENDER_PATTERNS = {
    "women/ladies": r"\b(?:women|womens|women's|woman|ladies|lady)\b",
    "men/gents": r"\b(?:men|mens|men's|gents)\b",
    "boys": r"\b(?:boys?|boys')\b|\bboy's\b",
    "girls": r"\b(?:girls?|girls')\b|\bgirl's\b",
    "baby/infant": r"\b(?:baby|babies|infant|infants|newborn|toddler)\b",
    "kids": r"\bkids?\b|\bchildren\b",
    "unisex": r"\bunisex\b",
}
# Child categories are CamelCase names that start with the group ("WomensKurtasKurtis").
# Anchoring at the start avoids matching "men" inside "womens".
_CATEGORY_PREFIX = {
    "women/ladies": r"^(?:womens?|ladies)", "men/gents": r"^mens?", "boys": r"^boys",
    "girls": r"^girls", "baby/infant": r"^baby", "kids": r"^kids", "unisex": r"^unisex",
}
FABRIC_WORDS = [
    "cotton", "polyester", "silk", "georgette", "denim", "linen", "viscose", "rayon",
    "chiffon", "crepe", "satin", "wool", "leather", "nylon", "velvet", "net", "lycra",
    "fleece", "khadi", "chanderi", "organza", "jacquard", "spandex", "elastane",
]


def keyword_coverage(raw: pd.DataFrame) -> Tables:
    """How many names/categories literally contain gender and fabric words."""
    n = len(raw)
    name = raw["product_name"].fillna("").str.lower()
    child = raw["sales_rank_in_child_category"].map(first_category).fillna("").str.lower()

    rows = []
    in_name = pd.DataFrame({k: name.str.contains(v, regex=True) for k, v in GENDER_PATTERNS.items()})
    in_cat = pd.DataFrame({k: child.str.contains(p, regex=True) for k, p in _CATEGORY_PREFIX.items()})
    for k in GENDER_PATTERNS:
        rows.append({"term": k, "rows_in_name": int(in_name[k].sum()), "rows_in_child_category": int(in_cat[k].sum())})
    any_name = in_name.any(axis=1)
    any_cat = in_cat.any(axis=1)
    gender_hits = in_name.sum(axis=1)

    fab = pd.DataFrame({w: name.str.contains(rf"\b{w}\b", regex=True) for w in FABRIC_WORDS})
    fabric_rows = (
        pd.DataFrame({"fabric_word": fab.columns, "rows_in_name": fab.sum().values})
        .sort_values("rows_in_name", ascending=False).reset_index(drop=True)
    )
    fab_hits = fab.sum(axis=1)
    return {
        "Gender / age words": pd.DataFrame(rows),
        "Gender coverage": _kv([
            ("rows with at least one gender/age word in name", int(any_name.sum())),
            ("rows with at least one gender/age word in child category", int(any_cat.sum())),
            ("rows with a gender/age word in name or child category", int((any_name | any_cat).sum())),
            ("rows with a gender/age word in name or child category (%)", _pct((any_name | any_cat).sum(), n)),
            ("rows with no gender/age word in either", int((~(any_name | any_cat)).sum())),
            ("rows whose name matches 2 or more gender/age groups", int((gender_hits >= 2).sum())),
            ("rows with women/ladies AND men/gents word in name", int((in_name["women/ladies"] & in_name["men/gents"]).sum())),
        ]),
        "Fabric words in name": fabric_rows,
        "Fabric coverage": _kv([
            ("rows with at least one fabric word in name", int((fab_hits >= 1).sum())),
            ("rows with at least one fabric word in name (%)", _pct((fab_hits >= 1).sum(), n)),
            ("rows with 2 or more fabric words", int((fab_hits >= 2).sum())),
        ]),
    }


def co_purchase(raw: pd.DataFrame) -> Tables:
    n = len(raw)
    s = raw["other_items_customers_buy"].dropna().astype(str)
    items = s.map(lambda x: [t.strip() for t in x.split("|") if t.strip()])
    names = set(raw["product_name"].fillna("").str.strip())
    flat = [t for lst in items for t in lst]
    hit = sum(t in names for t in flat)
    return {
        "other_items_customers_buy": _kv([
            ("rows with a value", int(s.size)),
            ("rows with a value (%)", _pct(s.size, n)),
            ("titles per row: median", float(items.map(len).median())),
            ("titles per row: max", int(items.map(len).max())),
            ("total titles listed", len(flat)),
            ("titles that exactly equal a product_name in the dataset", int(hit)),
            ("titles that exactly equal a product_name (%)", _pct(hit, len(flat))),
        ]),
    }


def relationships(raw: pd.DataFrame) -> Tables:
    """Pairwise facts between numeric fields, and price by category."""
    df = pd.DataFrame({
        "price": raw["sales_price"].map(parse_price),
        "rating": pd.to_numeric(raw["rating"], errors="coerce"),
        "review_count": raw["product_details__k_v_pairs"].map(parse_review_count),
        "weight_g": raw["weight"].map(parse_weight_grams),
        "child": raw["sales_rank_in_child_category"].map(first_category),
    })
    ranks = df[["price", "rating", "review_count", "weight_g"]].rank()
    corr = ranks.corr().round(3)  # Spearman = Pearson on ranks
    by_cat = (
        df.dropna(subset=["child", "price"]).groupby("child")["price"]
        .agg(rows="count", median="median", p10=lambda s: s.quantile(0.1), p90=lambda s: s.quantile(0.9))
        .sort_values("rows", ascending=False).head(10).round(0).astype({"rows": int}).reset_index()
    )
    return {
        "Spearman rank correlation (pairwise-complete rows)": corr.rename_axis("field").reset_index(),
        "Price by child category (10 largest categories)": by_cat,
    }


SECTIONS = [
    ("1. Overview", overview),
    ("2. Identity and duplicates", identity),
    ("3. Text fields", text_fields),
    ("4. Brand", brand),
    ("5. Price", price),
    ("6. Weight", weight),
    ("7. Ratings and reviews", ratings),
    ("8. Categories", categories),
    ("9. Colour", colour),
    ("10. Images", images),
    ("11. Commerce and metadata", commerce_fields),
    ("12. Dates", dates),
    ("13. Gender and fabric words", keyword_coverage),
    ("14. Co-purchase text", co_purchase),
    ("15. Relationships", relationships),
]


# ---------- rendering ----------

def _fmt(v: object) -> str:
    if isinstance(v, float):
        return f"{v:,.3f}".rstrip("0").rstrip(".") if not np.isnan(v) else "-"
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    return str(v).replace("|", "\\|").replace("\n", " ")


def to_markdown(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(_fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def build_report(raw: pd.DataFrame) -> str:
    parts = ["# Exploratory data analysis: Amazon Fashion (India) 30k sample\n",
             "Generated by `scripts/run_eda.py` from `similarity.eda`. "
             "Every figure is a count or summary of the raw file; nothing here is modelled.\n"]
    for title, fn in SECTIONS:
        parts.append(f"\n## {title}\n")
        for name, table in fn(raw).items():
            parts.append(f"\n**{name}**\n\n{to_markdown(table)}\n")
    return "\n".join(parts)


def write_report(raw: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_report(raw), encoding="utf-8")
    return path
