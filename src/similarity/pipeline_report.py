from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from similarity.config import Settings, get_settings
from similarity.eda import to_markdown
from similarity.pipeline import PipelineState

COVERAGE_COLUMNS = [
    "name", "name_key", "brand", "brand_key", "color", "color_family", "price", "weight_g",
    "child_category", "browsenode", "browsenode_filled", "gender_age", "fabric", "image_url",
    "name_clean", "text_clean", "size_tokens", "model_codes", "pack_count",
]

IntegrityCheck = tuple[tuple[str, ...], Callable[[PipelineState, Settings], int]]


def build_step_history_table(state: PipelineState) -> pd.DataFrame:
    rows = [
        (record.name, record.rows_before, record.rows_after, record.columns_after, record.seconds)
        for record in state.history
    ]
    return pd.DataFrame(rows, columns=["step", "rows_before", "rows_after", "columns_after", "seconds"])


def build_near_duplicate_summary(table: pd.DataFrame) -> pd.DataFrame:
    if "dup_group" not in table.columns:
        return pd.DataFrame(columns=["metric", "value"])
    sizes = table["dup_group"].value_counts()
    repeated = sizes[sizes > 1]
    rows = [
        ("rows", len(table)),
        ("distinct products after near-duplicate grouping", len(sizes)),
        ("near-duplicate groups with 2+ rows", len(repeated)),
        ("rows inside those groups", int(repeated.sum())),
        ("largest group", int(sizes.max())),
    ]
    return pd.DataFrame(rows, columns=["metric", "value"])


def build_coverage_table(table: pd.DataFrame) -> pd.DataFrame:
    total = len(table)
    rows = []
    for column in COVERAGE_COLUMNS:
        if column in table.columns:
            present = int(table[column].notna().sum())
            rows.append((column, present, round(100 * present / total, 1), total - present))
    if "review_count" in table.columns:
        reviewed = int((table["review_count"] > 0).sum())
        rows.append(("review_count > 0", reviewed, round(100 * reviewed / total, 1), total - reviewed))
    return pd.DataFrame(rows, columns=["feature", "present", "present_%", "missing"])


def count_where(mask: pd.Series) -> int:
    return int(mask.sum())


INTEGRITY_CHECKS: dict[str, IntegrityCheck] = {
    "name_clean missing or empty": (
        ("name_clean",),
        lambda state, s: count_where(state.table["name_clean"].isna() | (state.table["name_clean"] == "")),
    ),
    "name_clean or text_clean with non-ASCII characters": (
        ("name_clean", "text_clean"),
        lambda state, s: count_where(
            ~state.table["name_clean"].fillna("").map(str.isascii) | ~state.table["text_clean"].fillna("").map(str.isascii)
        ),
    ),
    "name_clean shorter than 2 words": (
        ("name_clean",),
        lambda state, s: count_where(state.table["name_clean"].fillna("").str.split().str.len() < 2),
    ),
    "duplicate ASINs left": ((), lambda state, s: int(state.metrics.get("asin_duplicates_left", 0))),
    "duplicate product_id left": (("product_id",), lambda state, s: count_where(state.table["product_id"].duplicated())),
    "empty names": (("name",), lambda state, s: count_where(state.table["name"].str.strip() == "")),
    "name_key missing": (("name_key",), lambda state, s: count_where(state.table["name_key"].isna())),
    "price not positive": (("price",), lambda state, s: count_where(state.table["price"] <= 0)),
    "weight_g equal to a known placeholder": (
        ("weight_g",),
        lambda state, s: count_where(state.table["weight_g"].round(2).isin(s.weight_placeholder_values_g)),
    ),
    "weight_g outside allowed range": (
        ("weight_g",),
        lambda state, s: count_where((state.table["weight_g"] < s.weight_min_g) | (state.table["weight_g"] > s.weight_max_g)),
    ),
    "rating outside 1-5": (("rating",), lambda state, s: count_where((state.table["rating"] < 1) | (state.table["rating"] > 5))),
    "rating_adjusted outside 1-5": (
        ("rating_adjusted",),
        lambda state, s: count_where((state.table["rating_adjusted"] < 1) | (state.table["rating_adjusted"] > 5)),
    ),
    "rating_adjusted missing": (("rating_adjusted",), lambda state, s: count_where(state.table["rating_adjusted"].isna())),
    "brand present but brand_key missing": (
        ("brand", "brand_key"),
        lambda state, s: count_where(state.table["brand"].notna() & state.table["brand_key"].isna()),
    ),
    "color present but color_family missing": (
        ("color", "color_family"),
        lambda state, s: count_where(state.table["color"].notna() & state.table["color_family"].isna()),
    ),
    "negative review_count": (("review_count",), lambda state, s: count_where(state.table["review_count"] < 0)),
    "browsenode_filled differs from original browsenode where original exists": (
        ("browsenode", "browsenode_filled"),
        lambda state, s: count_where(
            state.table["browsenode"].notna() & (state.table["browsenode"] != state.table["browsenode_filled"])
        ),
    ),
}


def build_integrity_table(state: PipelineState, settings: Settings) -> pd.DataFrame:
    rows = []
    for label, (required_columns, check) in INTEGRITY_CHECKS.items():
        if all(column in state.table.columns for column in required_columns):
            rows.append((label, check(state, settings)))
    return pd.DataFrame(rows, columns=["check", "violations"])


def build_rating_summary(table: pd.DataFrame) -> pd.DataFrame:
    needed = {"rating", "review_count", "rating_adjusted"}
    if not needed.issubset(table.columns):
        return pd.DataFrame(columns=["metric", "value"])
    reviewed = table["review_count"] > 0
    neutral = table.loc[reviewed, "rating"].mean()
    single_review_top = (table["review_count"] == 1) & (table["rating"] == 5.0)
    rows = [
        ("reviewed products", int(reviewed.sum())),
        ("products with a rating and 0 reviews", int((~reviewed).sum())),
        ("neutral rating (mean of reviewed products)", round(float(neutral), 4)),
        ("0-review products whose adjusted rating equals the neutral rating",
         int(np.isclose(table.loc[~reviewed, "rating_adjusted"], neutral).sum())),
        ("mean adjusted rating, 1 review and rating 5.0",
         round(float(table.loc[single_review_top, "rating_adjusted"].mean()), 3)),
    ]
    return pd.DataFrame(rows, columns=["metric", "value"])


def render_pipeline_report(state: PipelineState, settings: Settings | None = None) -> str:
    settings = settings or get_settings()
    sections = [
        ("Steps run", build_step_history_table(state)),
        ("Near-duplicate grouping", build_near_duplicate_summary(state.table)),
        ("Feature coverage in the final table", build_coverage_table(state.table)),
        ("Integrity checks (every violation count should be 0)", build_integrity_table(state, settings)),
        ("Rating adjustment", build_rating_summary(state.table)),
    ]
    parts = ["# Pipeline report\n"]
    for title, table in sections:
        if len(table):
            parts.append(f"\n## {title}\n\n{to_markdown(table)}\n")
    return "\n".join(parts)


def save_pipeline_outputs(
    state: PipelineState,
    settings: Settings | None = None,
    table_name: str = "products.parquet",
    report_path: Path = Path("reports/pipeline_report.md"),
) -> tuple[Path, Path]:
    settings = settings or get_settings()
    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    table_path = settings.artifacts_dir / table_name
    state.table.to_parquet(table_path, index=False)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_pipeline_report(state, settings), encoding="utf-8")
    return table_path, report_path
