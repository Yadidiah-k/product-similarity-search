from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from similarity.categorical import (
    KID_GROUPS,
    add_categorical_features,
    extract_gender_age_from_category,
    extract_gender_age_from_name,
    find_gender_age_words,
    list_fabrics_in_name,
)
from similarity.data import load_clean

CONFLICT_EXAMPLES = 15


def print_counts(title: str, values: pd.Series) -> None:
    print(f"\n{title}")
    print(values.value_counts(dropna=False).to_string())


def report_gender_age(df: pd.DataFrame) -> None:
    total = len(df)
    print_counts("gender_age values", df["gender_age"])
    print(f"gender_age coverage: {df['gender_age'].notna().sum()} of {total} ({df['gender_age'].notna().mean():.1%})")

    from_name = df["name"].map(extract_gender_age_from_name)
    from_category = df["child_category"].map(extract_gender_age_from_category)
    groups = df["name"].map(find_gender_age_words)
    both = from_name.notna() & from_category.notna()
    kids_fit = (from_name == "kids") & from_category.isin(KID_GROUPS)
    agree = both & ((from_name == from_category) | kids_fit)
    conflict = both & ~agree
    print(f"\nrows with a category value: {from_category.notna().sum()}")
    print(f"rows with a single resolved name value: {from_name.notna().sum()}")
    print(f"both give a value: {both.sum()}, agree: {agree.sum()} ({agree.sum() / both.sum():.1%}), conflict: {conflict.sum()} ({conflict.sum() / both.sum():.1%})")
    print(f"  of the agreeing rows, name says kids and category says boys/girls/baby: {kids_fit.sum()}")
    print(f"name has 2+ incompatible groups (name value None): {((groups.map(len) > 0) & from_name.isna()).sum()}")
    print(f"category only (no name word): {(from_category.notna() & groups.map(len).eq(0)).sum()}")
    print(f"name only (no category value): {(from_name.notna() & from_category.isna()).sum()}")
    kids_resolved = (from_name == "kids")
    print(f"name resolves to kids: {kids_resolved.sum()}, of which kept as category value: {(kids_resolved & df['gender_age'].isin(['boys', 'girls', 'baby'])).sum()}, kept as kids: {(df['gender_age'] == 'kids').sum()}")
    final_none_with_evidence = df["gender_age"].isna() & (from_category.notna() | groups.map(len).gt(0))
    print(f"None despite some evidence (conflict or mixed): {final_none_with_evidence.sum()}; None with no evidence: {(df['gender_age'].isna() & ~final_none_with_evidence).sum()}")

    print(f"\nconflict examples (name value vs category value), first {CONFLICT_EXAMPLES} of {conflict.sum()} spread over the table")
    sample = df[conflict].iloc[:: max(1, conflict.sum() // CONFLICT_EXAMPLES)].head(CONFLICT_EXAMPLES)
    for index, row in sample.iterrows():
        print(f"  name={from_name[index]!r} category={from_category[index]!r} | {row['child_category']} | {row['name'][:110]}")


def report_fabric(df: pd.DataFrame) -> None:
    total = len(df)
    fabrics = df["name"].map(list_fabrics_in_name)
    counts = fabrics.map(len)
    print_counts("fabric values (primary = earliest mention)", df["fabric"])
    print(f"\nfabric coverage: {df['fabric'].notna().sum()} of {total} ({df['fabric'].notna().mean():.1%})")
    print(f"names with 2+ distinct fabrics: {(counts >= 2).sum()}; they keep the earliest one")
    print(f"names with 3+ distinct fabrics: {(counts >= 3).sum()}")
    multi = fabrics[counts >= 2].map(lambda found: " + ".join(sorted(found[:2])))
    print("most common fabric pairs among multi-fabric names:")
    print(multi.value_counts().head(8).to_string())


def report_color(df: pd.DataFrame) -> None:
    total = len(df)
    print(f"\ncolour from name: {df['color'].notna().sum()} of {total} ({df['color'].notna().mean():.1%})")
    print(f"colour family: {df['color_family'].notna().sum()} of {total} ({df['color_family'].notna().mean():.1%})")
    unmapped = df[df["color"].notna() & df["color_family"].isna()]["color"]
    print(f"colours with no family: {len(unmapped)} {sorted(unmapped.unique())}")
    print_counts("colour family values", df["color_family"].dropna())
    print(f"distinct colours before: {df['color'].nunique()}, families after: {df['color_family'].nunique()}")


def main() -> None:
    df = add_categorical_features(load_clean())
    print(f"rows: {len(df)}")
    report_gender_age(df)
    report_fabric(df)
    report_color(df)


if __name__ == "__main__":
    main()
