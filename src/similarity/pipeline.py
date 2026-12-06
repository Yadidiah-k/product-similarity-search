from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from similarity.categorical import add_categorical_features
from similarity.config import Settings, get_settings
from similarity.data import clean, load_raw
from similarity.duplicates import drop_exact_duplicates, find_near_duplicates
from similarity.eda import to_markdown
from similarity.imputation import fill_browsenode_from_child_category

COVERAGE_COLUMNS = [
    "name", "name_key", "brand", "brand_key", "color", "color_family", "price", "weight_g",
    "child_category", "browsenode", "browsenode_filled", "gender_age", "fabric", "image_url",
]


@dataclass
class PipelineResult:
    products: pd.DataFrame
    step_counts: pd.DataFrame
    coverage: pd.DataFrame
    integrity_checks: pd.DataFrame
    rating_summary: pd.DataFrame


def count_rows_in_near_duplicate_groups(groups: pd.Series) -> tuple[int, int, int]:
    sizes = groups.value_counts()
    repeated = sizes[sizes > 1]
    return len(sizes), len(repeated), int(repeated.sum())


def build_step_counts(
    raw_rows: int, deduped_rows: int, cleaned_rows: int, groups: pd.Series
) -> pd.DataFrame:
    distinct, repeated_groups, rows_in_repeated = count_rows_in_near_duplicate_groups(groups)
    rows = [
        ("raw rows", raw_rows),
        ("rows after exact-duplicate removal (same ASIN)", deduped_rows),
        ("rows after cleaning", cleaned_rows),
        ("distinct products after near-duplicate grouping", distinct),
        ("near-duplicate groups with 2+ rows", repeated_groups),
        ("rows inside those groups", rows_in_repeated),
    ]
    return pd.DataFrame(rows, columns=["step", "rows"])


def build_coverage_table(products: pd.DataFrame) -> pd.DataFrame:
    total = len(products)
    rows = []
    for column in COVERAGE_COLUMNS:
        present = int(products[column].notna().sum())
        rows.append((column, present, round(100 * present / total, 1), total - present))
    reviewed = int((products["review_count"] > 0).sum())
    rows.append(("review_count > 0", reviewed, round(100 * reviewed / total, 1), total - reviewed))
    return pd.DataFrame(rows, columns=["feature", "present", "present_%", "missing"])


def build_integrity_checks(deduped_raw: pd.DataFrame, products: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    placeholder_weights = products["weight_g"].round(2).isin(settings.weight_placeholder_values_g)
    checks = [
        ("duplicate ASINs left", int(deduped_raw["asin"].duplicated().sum())),
        ("duplicate product_id left", int(products["product_id"].duplicated().sum())),
        ("empty names", int((products["name"].str.strip() == "").sum())),
        ("name_key missing", int(products["name_key"].isna().sum())),
        ("price not positive", int((products["price"] <= 0).sum())),
        ("weight_g equal to a known placeholder", int(placeholder_weights.sum())),
        ("weight_g outside allowed range", int(
            ((products["weight_g"] < settings.weight_min_g) | (products["weight_g"] > settings.weight_max_g)).sum()
        )),
        ("rating outside 1-5", int(((products["rating"] < 1) | (products["rating"] > 5)).sum())),
        ("rating_adjusted outside 1-5", int(((products["rating_adjusted"] < 1) | (products["rating_adjusted"] > 5)).sum())),
        ("rating_adjusted missing", int(products["rating_adjusted"].isna().sum())),
        ("brand present but brand_key missing", int((products["brand"].notna() & products["brand_key"].isna()).sum())),
        ("color present but color_family missing", int((products["color"].notna() & products["color_family"].isna()).sum())),
        ("negative review_count", int((products["review_count"] < 0).sum())),
        ("browsenode_filled differs from original browsenode where original exists", int(
            (products["browsenode"].notna() & (products["browsenode"] != products["browsenode_filled"])).sum()
        )),
    ]
    return pd.DataFrame(checks, columns=["check", "violations"])


def build_rating_summary(products: pd.DataFrame) -> pd.DataFrame:
    reviewed = products["review_count"] > 0
    neutral = products.loc[reviewed, "rating"].mean()
    rows = [
        ("reviewed products", int(reviewed.sum())),
        ("products with a rating and 0 reviews", int((~reviewed).sum())),
        ("neutral rating (mean of reviewed products)", round(float(neutral), 4)),
        ("0-review products whose adjusted rating equals the neutral rating",
         int(np.isclose(products.loc[~reviewed, "rating_adjusted"], neutral).sum())),
        ("mean adjusted rating, 1 review and rating 5.0",
         round(float(products.loc[(products["review_count"] == 1) & (products["rating"] == 5.0), "rating_adjusted"].mean()), 3)),
    ]
    return pd.DataFrame(rows, columns=["metric", "value"])


def run_normalization_pipeline(raw: pd.DataFrame | None = None, settings: Settings | None = None) -> PipelineResult:
    settings = settings or get_settings()
    raw = load_raw() if raw is None else raw
    deduped = drop_exact_duplicates(raw, key="asin", tiebreak="crawl_timestamp")
    cleaned = clean(deduped, settings)
    products = fill_browsenode_from_child_category(add_categorical_features(cleaned))
    products["dup_group"] = find_near_duplicates(products)
    return PipelineResult(
        products=products,
        step_counts=build_step_counts(len(raw), len(deduped), len(cleaned), products["dup_group"]),
        coverage=build_coverage_table(products),
        integrity_checks=build_integrity_checks(deduped, products, settings),
        rating_summary=build_rating_summary(products),
    )


def render_pipeline_report(result: PipelineResult) -> str:
    sections = [
        ("Row counts through the pipeline", result.step_counts),
        ("Feature coverage in the final table", result.coverage),
        ("Integrity checks (every violation count should be 0)", result.integrity_checks),
        ("Rating adjustment", result.rating_summary),
    ]
    parts = ["# Normalisation pipeline report\n"]
    for title, table in sections:
        parts.append(f"\n## {title}\n\n{to_markdown(table)}\n")
    return "\n".join(parts)


def save_pipeline_outputs(result: PipelineResult, settings: Settings | None = None) -> tuple[Path, Path]:
    settings = settings or get_settings()
    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    table_path = settings.artifacts_dir / "products.parquet"
    result.products.to_parquet(table_path, index=False)
    report_path = Path("reports/pipeline_report.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_pipeline_report(result), encoding="utf-8")
    return table_path, report_path
