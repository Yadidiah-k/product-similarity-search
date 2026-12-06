from pathlib import Path

import numpy as np
import pandas as pd

from similarity.data import load_clean

ARTIFACTS_DIR = Path("artifacts")
PRICE_TOLERANCE = 0.02
EXAMPLE_COUNT = 12
PHASH_BITS = 64
MISSING_BRAND_KEY = "__missing_brand__"
MISSING_COLOR = "__missing_color__"


def fill_missing_keys(catalog: pd.DataFrame) -> pd.DataFrame:
    filled = catalog.copy()
    filled["brand_group"] = filled["brand_key"].fillna(MISSING_BRAND_KEY).replace("", MISSING_BRAND_KEY)
    return filled


def colors_are_compatible(first, second) -> bool:
    if pd.isna(first) or pd.isna(second):
        return True
    return first == second


def prices_are_compatible(first, second) -> bool:
    if pd.isna(first) or pd.isna(second):
        return True
    return abs(first - second) <= PRICE_TOLERANCE * max(first, second)


def find_text_linked_pairs(catalog: pd.DataFrame) -> list[tuple[int, int]]:
    pairs = []
    grouped = catalog.groupby(["brand_group", "name_key"]).indices
    for positions in grouped.values():
        if len(positions) < 2:
            continue
        for left_index in range(len(positions)):
            for right_index in range(left_index + 1, len(positions)):
                left, right = positions[left_index], positions[right_index]
                first, second = catalog.iloc[left], catalog.iloc[right]
                if first["image_url"] == second["image_url"]:
                    continue
                if not prices_are_compatible(first["price"], second["price"]):
                    continue
                if not colors_are_compatible(first["color"], second["color"]):
                    continue
                pairs.append((left, right))
    return pairs


def hamming_from_hex(first_hex: str, second_hex: str) -> int:
    return bin(int(first_hex, 16) ^ int(second_hex, 16)).count("1")


def summarize_distribution(name: str, values: np.ndarray) -> None:
    percentiles = np.percentile(values, [10, 50, 90])
    print(
        f"{name}: n={len(values)} min={values.min():.4f} p10={percentiles[0]:.4f} "
        f"median={percentiles[1]:.4f} p90={percentiles[2]:.4f} max={values.max():.4f}"
    )


def main() -> None:
    catalog = fill_missing_keys(load_clean())
    manifest = pd.read_csv(ARTIFACTS_DIR / "image_manifest.csv", keep_default_na=False)
    embeddings = np.load(ARTIFACTS_DIR / "image_embeddings.npy")
    row_of = {product_id: row for row, product_id in enumerate(manifest["product_id"])}
    is_valid = (manifest["status"] == "ok").to_numpy()
    phash_hex = manifest["phash_hex"].tolist()

    catalog = catalog[catalog["image_url"].notna()].reset_index(drop=True)
    pairs = find_text_linked_pairs(catalog)
    print(f"text-linked pairs with different image_url: {len(pairs)}")

    measured = []
    for left, right in pairs:
        left_row = row_of[catalog.iloc[left]["product_id"]]
        right_row = row_of[catalog.iloc[right]["product_id"]]
        if not (is_valid[left_row] and is_valid[right_row]):
            continue
        distance = hamming_from_hex(phash_hex[left_row], phash_hex[right_row])
        cosine = float(embeddings[left_row] @ embeddings[right_row])
        measured.append((left, right, distance, cosine))
    print(f"pairs where both images are valid: {len(measured)}")

    distances = np.array([item[2] for item in measured])
    cosines = np.array([item[3] for item in measured])
    summarize_distribution("phash hamming", distances)
    summarize_distribution("clip cosine", cosines)
    for limit in (4, 8, 12):
        print(f"phash distance <= {limit}: {int((distances <= limit).sum())}")
    for floor in (0.95, 0.90):
        print(f"clip cosine >= {floor}: {int((cosines >= floor).sum())}")

    print("baseline random different products (sample): phash min 14 median 30 max 42; clip min 0.46 median 0.67 max 0.95")

    generator = np.random.default_rng(0)
    chosen = generator.choice(len(measured), size=min(EXAMPLE_COUNT, len(measured)), replace=False)
    print("example pairs:")
    for position in sorted(chosen):
        left, right, distance, cosine = measured[position]
        first, second = catalog.iloc[left], catalog.iloc[right]
        print(f"- {first['name']} | price {first['price']} vs {second['price']} | phash {distance} clip {cosine:.4f}")
        print(f"    {first['image_url']}")
        print(f"    {second['image_url']}")


if __name__ == "__main__":
    main()
