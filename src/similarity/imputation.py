import pandas as pd


def build_child_category_to_browsenode_map(products: pd.DataFrame) -> pd.Series:
    labelled = products.dropna(subset=["browsenode", "child_category"])
    return labelled.groupby("child_category")["browsenode"].agg(lambda nodes: nodes.value_counts().index[0])


def fill_browsenode_from_child_category(products: pd.DataFrame) -> pd.DataFrame:
    child_to_node = build_child_category_to_browsenode_map(products)
    inferred = products["child_category"].map(child_to_node)
    filled = products["browsenode"].astype(object).where(products["browsenode"].notna(), inferred)
    was_filled = products["browsenode"].isna() & filled.notna()
    return products.assign(browsenode_filled=filled.astype("string"), browsenode_was_filled=was_filled)
