from __future__ import annotations

import pandas as pd

from similarity.categorical import add_categorical_features
from similarity.config import Settings, get_settings
from similarity.data import clean, load_raw
from similarity.duplicates import drop_exact_duplicates, find_near_duplicates
from similarity.imputation import fill_browsenode_from_child_category
from similarity.pipeline import Pipeline, PipelineState, PipelineStep, build_table_step
from similarity.text_cleaning import add_text_columns


def drop_exact_duplicates_step(state: PipelineState, settings: Settings) -> PipelineState:
    deduped = drop_exact_duplicates(state.table, key="asin", tiebreak="crawl_timestamp")
    state.metrics["asin_duplicates_left"] = int(deduped["asin"].duplicated().sum())
    state.table = deduped
    return state


def group_near_duplicates(table: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    return table.assign(dup_group=find_near_duplicates(table))


def build_normalization_pipeline(settings: Settings | None = None) -> Pipeline:
    return Pipeline(
        [
            PipelineStep("drop_exact_duplicates", drop_exact_duplicates_step, ("asin", "crawl_timestamp")),
            build_table_step("clean_fields", clean, ("uniq_id", "product_name")),
            build_table_step("add_text_columns", add_text_columns, ("name", "brand", "child_category")),
            build_table_step("add_categorical_features", lambda table, s: add_categorical_features(table), ("name", "child_category", "color")),
            build_table_step("fill_browsenode", lambda table, s: fill_browsenode_from_child_category(table), ("browsenode", "child_category")),
            build_table_step("group_near_duplicates", group_near_duplicates, ("name_key", "brand_key", "price", "color", "image_url")),
        ],
        settings or get_settings(),
    )


def run_normalization_pipeline(raw: pd.DataFrame | None = None, settings: Settings | None = None) -> PipelineState:
    pipeline = build_normalization_pipeline(settings)
    return pipeline.run(load_raw() if raw is None else raw)
