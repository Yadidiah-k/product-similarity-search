import sys
import time
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from similarity.config import get_settings
from similarity.data import load_raw
from similarity.eda import to_markdown
from similarity.image_steps import (
    NO_EMBEDDING_ROW,
    STATUS_OK,
    build_image_pipeline,
    load_image_embeddings,
    open_image_embeddings,
    read_image_manifest,
)
from similarity.pipeline_report import render_pipeline_report

TABLE_NAME = "products_with_images.parquet"
REPORT_PATH = Path("reports/image_pipeline_report.md")
SAMPLE_SIZE = 20
SAMPLE_SEED = 0
NORM_TOLERANCE = 1e-4


def build_status_table(table: pd.DataFrame) -> pd.DataFrame:
    counts = table["image_status"].value_counts()
    return pd.DataFrame({"image_status": counts.index, "rows": counts.values})


def build_coverage_summary(table: pd.DataFrame) -> pd.DataFrame:
    rows = [
        ("rows", len(table)),
        ("rows with a phash", int(table["image_phash"].notna().sum())),
        ("rows with a valid embedding", int((table["image_embedding_row"] != NO_EMBEDDING_ROW).sum())),
    ]
    return pd.DataFrame(rows, columns=["metric", "value"])


def pick_alignment_sample_with_failures(table: pd.DataFrame) -> pd.DataFrame:
    failed = table[~table["image_status"].isin([STATUS_OK, "no_image"])]
    ok = table[table["image_status"] == STATUS_OK]
    return pd.concat([ok.sample(SAMPLE_SIZE - 5, random_state=SAMPLE_SEED), failed.head(5)])


def check_alignment_on_embeddings(table: pd.DataFrame, settings) -> pd.DataFrame:
    manifest = read_image_manifest(settings)
    source = open_image_embeddings(settings)
    position_of = {product_id: position for position, product_id in enumerate(manifest["product_id"])}
    status_of = dict(zip(manifest["product_id"], manifest["status"]))
    records = []
    for _, product in pick_alignment_sample_with_failures(table).iterrows():
        position = position_of[product["product_id"]]
        row = int(product["image_embedding_row"])
        status = status_of[product["product_id"]]
        norm = float(np.linalg.norm(source[position]))
        records.append(
            (
                product["product_id"],
                status,
                row if row >= 0 else "none",
                row == position if status == STATUS_OK else row == NO_EMBEDDING_ROW,
                round(norm, 5),
                abs(norm - (1.0 if status == STATUS_OK else 0.0)) < NORM_TOLERANCE,
            )
        )
    return pd.DataFrame(records, columns=["product_id", "manifest_status", "embedding_row", "row_matches_manifest", "norm", "norm_ok"])


def check_matrix_alignment(table: pd.DataFrame, settings) -> pd.DataFrame:
    matrix, valid = load_image_embeddings(table, settings)
    norms = np.linalg.norm(matrix, axis=1)
    ok = table["image_status"].to_numpy() == STATUS_OK
    rows = [
        ("matrix shape", f"{matrix.shape[0]} x {matrix.shape[1]}"),
        ("valid mask equals status == ok", bool((valid == ok).all())),
        ("valid rows with norm 1.0", int((np.abs(norms[valid] - 1.0) < NORM_TOLERANCE).sum())),
        ("valid rows total", int(valid.sum())),
        ("invalid rows with zero vector", int((norms[~valid] == 0).sum())),
        ("invalid rows total", int((~valid).sum())),
    ]
    return pd.DataFrame(rows, columns=["check", "value"])


def build_group_embedding_share(table: pd.DataFrame) -> pd.DataFrame:
    sizes = table["dup_group"].value_counts()
    repeated = table[table["dup_group"].isin(sizes[sizes > 1].index)]
    valid = repeated["image_embedding_row"] != NO_EMBEDDING_ROW
    all_valid = valid.groupby(repeated["dup_group"]).all()
    rows = [
        ("near-duplicate groups with 2+ rows", len(all_valid)),
        ("groups whose members all have valid embeddings", int(all_valid.sum())),
        ("share of groups", round(float(all_valid.mean()), 4)),
    ]
    return pd.DataFrame(rows, columns=["metric", "value"])


def compute_hamming_distance(first_hex: str, second_hex: str) -> int:
    return bin(int(first_hex, 16) ^ int(second_hex, 16)).count("1")


def collect_group_pair_distances(table: pd.DataFrame, matrix: np.ndarray) -> pd.DataFrame:
    sizes = table["dup_group"].value_counts()
    records = []
    for group, members in table[table["dup_group"].isin(sizes[sizes > 1].index)].groupby("dup_group"):
        for first, second in combinations(members.index, 2):
            first_row, second_row = table.index.get_loc(first), table.index.get_loc(second)
            first_hash, second_hash = table.at[first, "image_phash"], table.at[second, "image_phash"]
            hamming = compute_hamming_distance(first_hash, second_hash) if first_hash and second_hash else None
            first_ok = table.at[first, "image_embedding_row"] != NO_EMBEDDING_ROW
            second_ok = table.at[second, "image_embedding_row"] != NO_EMBEDDING_ROW
            cosine = float(matrix[first_row] @ matrix[second_row]) if first_ok and second_ok else None
            records.append((group, hamming, cosine))
    return pd.DataFrame(records, columns=["dup_group", "hamming", "cosine"], dtype=object).astype(
        {"hamming": float, "cosine": float}
    )


def summarise_series(values: pd.Series) -> list:
    clean = values.dropna()
    if clean.empty:
        return [0, None, None, None]
    return [len(clean), round(float(clean.min()), 4), round(float(clean.median()), 4), round(float(clean.max()), 4)]


def build_pair_distance_table(pairs: pd.DataFrame) -> pd.DataFrame:
    worst = pairs.groupby("dup_group").agg(hamming=("hamming", "max"), cosine=("cosine", "min"))
    rows = [
        ["pHash Hamming, all member pairs"] + summarise_series(pairs["hamming"]),
        ["CLIP cosine, all member pairs"] + summarise_series(pairs["cosine"]),
        ["pHash Hamming, worst pair per group (max)"] + summarise_series(worst["hamming"]),
        ["CLIP cosine, worst pair per group (min)"] + summarise_series(worst["cosine"]),
    ]
    return pd.DataFrame(rows, columns=["measure", "n", "min", "median", "max"])


def render_image_sections(table: pd.DataFrame, settings) -> str:
    pairs = collect_group_pair_distances(table, load_image_embeddings(table, settings)[0])
    sections = [
        ("Image status", build_status_table(table)),
        ("Image feature coverage", build_coverage_summary(table)),
        (f"Alignment check on {SAMPLE_SIZE} sampled rows (embedding row vs manifest row, norm)", check_alignment_on_embeddings(table, settings)),
        ("Alignment check on the full embedding matrix", check_matrix_alignment(table, settings)),
        ("Near-duplicate groups and valid embeddings", build_group_embedding_share(table)),
        ("Near-duplicate groups in image space (URL-based groups, no thresholds applied)", build_pair_distance_table(pairs)),
    ]
    return "\n".join(f"\n## {title}\n\n{to_markdown(frame)}\n" for title, frame in sections)


def main() -> None:
    started = time.perf_counter()
    settings = get_settings()
    state = build_image_pipeline(settings).run(load_raw())
    table_path = settings.artifacts_dir / TABLE_NAME
    state.table.to_parquet(table_path, index=False)
    report = render_pipeline_report(state, settings).replace("# Pipeline report", "# Image pipeline report", 1)
    full_report = report + render_image_sections(state.table, settings)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(full_report, encoding="utf-8")
    print(full_report)
    print(f"Wrote {table_path} ({len(state.table)} rows, {state.table.shape[1]} columns) and {REPORT_PATH}")
    print(f"Total seconds: {time.perf_counter() - started:.1f}")


if __name__ == "__main__":
    main()
