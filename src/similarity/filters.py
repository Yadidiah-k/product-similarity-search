import pandas as pd

from similarity.config import Settings, get_settings

COMPATIBLE_GROUPS: dict[str, frozenset[str]] = {
    "women": frozenset({"women", "unisex"}),
    "men": frozenset({"men", "unisex"}),
    "unisex": frozenset({"women", "men", "unisex"}),
    "boys": frozenset({"boys", "kids"}),
    "girls": frozenset({"girls", "kids"}),
    "baby": frozenset({"baby", "kids"}),
    "kids": frozenset({"boys", "girls", "baby", "kids"}),
}


def select_compatible_gender_age(
    query_group: str | None,
    candidate_groups: pd.Series,
    settings: Settings | None = None,
) -> pd.Series:
    settings = settings or get_settings()
    if query_group is None or pd.isna(query_group):
        return pd.Series(True, index=candidate_groups.index)
    allowed = COMPATIBLE_GROUPS.get(query_group, frozenset({query_group}))
    known_and_allowed = candidate_groups.isin(allowed)
    if settings.gender_keep_unknown:
        return known_and_allowed | candidate_groups.isna()
    return known_and_allowed
