import pandas as pd

from similarity.data import load_clean
from similarity.duplicates import find_near_duplicates

pd.set_option("display.width", 220, "display.max_colwidth", 80)


def summarize(label: str, groups: pd.Series) -> None:
    sizes = groups.value_counts()
    multi = sizes[sizes > 1]
    print(f"{label}: rows={len(groups)} groups={len(sizes)} "
          f"groups_with_2+_rows={len(multi)} rows_in_them={int(multi.sum())} largest={int(sizes.max())}")


if __name__ == "__main__":
    df = load_clean()
    with_veto = find_near_duplicates(df, image_veto=True)
    without_veto = find_near_duplicates(df, image_veto=False)
    summarize("image veto ON ", with_veto)
    summarize("image veto OFF", without_veto)

    sizes = with_veto.value_counts()
    sample = sizes[sizes > 1].sample(15, random_state=0).index
    for g in sample:
        print(f"\n--- group {g} ---")
        print(df.loc[with_veto == g, ["name", "brand", "price", "color"]].to_string(header=False))
