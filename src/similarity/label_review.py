from __future__ import annotations

import numpy as np
import pandas as pd

from similarity.categorical import extract_gender_age_from_category, extract_gender_age_from_name
from similarity.config import Settings
from similarity.copurchase import collect_target_positions
from similarity.filters import COMPATIBLE_GROUPS
from similarity.pipeline import PipelineState, PipelineStep

REASON_NEIGHBOURS = "neighbours_and_child_category_disagree_with_browsenode"
REASON_GENDER = "name_gender_conflicts_with_category"


def build_usual_child_category_map(table: pd.DataFrame) -> pd.Series:
    labelled = table.dropna(subset=["browsenode_filled", "child_category"])
    return labelled.groupby("browsenode_filled")["child_category"].agg(lambda s: s.value_counts().index[0])


def find_neighbour_label_consensus(
    embeddings: np.ndarray,
    label_codes: np.ndarray,
    group_ids: np.ndarray,
    neighbour_count: int,
    chunk_size: int = 2000,
) -> tuple[np.ndarray, np.ndarray]:
    row_count = len(embeddings)
    predicted = np.full(row_count, -1, dtype=int)
    agreement = np.zeros(row_count)
    for start in range(0, row_count, chunk_size):
        stop = min(start + chunk_size, row_count)
        similarity = embeddings[start:stop] @ embeddings.T
        for offset in range(stop - start):
            similarity[offset, group_ids == group_ids[start + offset]] = -np.inf
        nearest = np.argpartition(-similarity, neighbour_count, axis=1)[:, :neighbour_count]
        for offset in range(stop - start):
            codes = label_codes[nearest[offset]]
            codes = codes[codes >= 0]
            if codes.size:
                counts = np.bincount(codes)
                predicted[start + offset] = counts.argmax()
                agreement[start + offset] = counts.max() / codes.size
    return predicted, agreement


def flag_neighbour_child_disagreement(table: pd.DataFrame, embeddings: np.ndarray, settings: Settings) -> pd.Series:
    label_codes, label_values = pd.factorize(table["browsenode_filled"])
    group_ids = table["dup_group"].to_numpy() if "dup_group" in table.columns else np.arange(len(table))
    predicted, agreement = find_neighbour_label_consensus(
        embeddings, label_codes, group_ids, settings.label_neighbour_count
    )
    predicted_node = pd.Series(
        np.where(predicted >= 0, label_values.to_numpy(dtype=object)[np.maximum(predicted, 0)], None), index=table.index
    )
    usual_child = build_usual_child_category_map(table)
    predicted_child = predicted_node.map(usual_child)
    disagrees = predicted_node.notna() & (predicted_node != table["browsenode_filled"])
    strong = pd.Series(agreement >= settings.label_min_neighbour_agreement, index=table.index)
    child_backs_neighbours = table["child_category"].notna() & (table["child_category"] == predicted_child)
    return disagrees & strong & child_backs_neighbours


def flag_gender_category_conflict(table: pd.DataFrame) -> pd.Series:
    name_group = table["name"].map(extract_gender_age_from_name)
    category_group = table["child_category"].map(extract_gender_age_from_category)
    conflicts = [
        name is not None and category is not None and category not in COMPATIBLE_GROUPS.get(name, {name})
        for name, category in zip(name_group, category_group)
    ]
    return pd.Series(conflicts, index=table.index)


def flag_suspect_labels(table: pd.DataFrame, embeddings: np.ndarray, settings: Settings) -> pd.DataFrame:
    neighbour_flag = flag_neighbour_child_disagreement(table, embeddings, settings)
    gender_flag = flag_gender_category_conflict(table)
    reason = pd.Series(None, index=table.index, dtype=object)
    reason[neighbour_flag] = REASON_NEIGHBOURS
    reason[gender_flag] = REASON_GENDER
    reason[neighbour_flag & gender_flag] = f"{REASON_NEIGHBOURS}+{REASON_GENDER}"
    return table.assign(label_suspect=neighbour_flag | gender_flag, label_suspect_reason=reason)


def count_same_browsenode_pairs(
    table: pd.DataFrame, targets: dict[int, set[int]], queries: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    node = table["browsenode_filled"].to_numpy(dtype=object)
    same = np.zeros(len(queries))
    total = np.zeros(len(queries))
    for index, query in enumerate(queries):
        if pd.isna(node[query]):
            continue
        for target in targets[query]:
            if pd.notna(node[target]):
                total[index] += 1
                same[index] += node[target] == node[query]
    return same, total


def compute_reliability_ratio(
    flagged_same: np.ndarray, flagged_total: np.ndarray, clean_same: np.ndarray, clean_total: np.ndarray
) -> float:
    flagged_rate = flagged_same.sum() / flagged_total.sum()
    clean_rate = clean_same.sum() / clean_total.sum()
    return float(min(1.0, flagged_rate / clean_rate))


def estimate_label_reliability_interval(
    table: pd.DataFrame, targets: dict[int, set[int]], resamples: int, seed: int = 0
) -> tuple[float, float, float]:
    suspect = table["label_suspect"].to_numpy()
    queries = np.array(sorted(targets))
    flagged_same, flagged_total = count_same_browsenode_pairs(table, targets, queries[suspect[queries]])
    clean_same, clean_total = count_same_browsenode_pairs(table, targets, queries[~suspect[queries]])
    point = compute_reliability_ratio(flagged_same, flagged_total, clean_same, clean_total)
    rng = np.random.default_rng(seed)
    ratios = []
    for _ in range(resamples):
        flagged_pick = rng.integers(0, len(flagged_same), len(flagged_same))
        clean_pick = rng.integers(0, len(clean_same), len(clean_same))
        if flagged_total[flagged_pick].sum() == 0:
            continue
        ratios.append(compute_reliability_ratio(
            flagged_same[flagged_pick], flagged_total[flagged_pick], clean_same[clean_pick], clean_total[clean_pick]
        ))
    low, high = np.percentile(ratios, [2.5, 97.5])
    return point, float(low), float(high)


def estimate_label_reliability(table: pd.DataFrame, targets: dict[int, set[int]]) -> float:
    return estimate_label_reliability_interval(table, targets, resamples=1)[0]


def flag_suspect_labels_step(state: PipelineState, settings: Settings) -> PipelineState:
    table = state.table.drop(columns=["label_suspect", "label_suspect_reason", "label_reliability"], errors="ignore")
    state.table = flag_suspect_labels(table, state.artifacts["text_embeddings"], settings)
    return state


def add_label_reliability_step(state: PipelineState, settings: Settings) -> PipelineState:
    targets = collect_target_positions(state.table)
    reliability, low, high = estimate_label_reliability_interval(
        state.table, targets, settings.label_reliability_bootstrap_resamples
    )
    state.metrics["suspect_label_reliability"] = reliability
    state.metrics["suspect_label_reliability_low"] = low
    state.metrics["suspect_label_reliability_high"] = high
    state.table = state.table.assign(label_reliability=np.where(state.table["label_suspect"], reliability, 1.0))
    return state


def build_label_review_steps() -> list[PipelineStep]:
    return [
        PipelineStep("flag_suspect_labels", flag_suspect_labels_step, ("browsenode_filled", "child_category", "name", "dup_group")),
        PipelineStep("add_label_reliability", add_label_reliability_step, ("label_suspect", "browsenode_filled", "product_id")),
    ]
