from __future__ import annotations

import re

import pandas as pd

from similarity.normalize import drop_apostrophes

KIDS = "kids"
BABY = "baby"
UNISEX = "unisex"
KID_GROUPS = frozenset({"boys", "girls", BABY})

GENDER_WORD_REGEXES = {
    "women": re.compile(r"\b(?:women|womens|woman|ladies|lady)\b"),
    "men": re.compile(r"\b(?:men|mens|gents|gentlemen)\b"),
    "boys": re.compile(r"\bboys?\b"),
    "girls": re.compile(r"\bgirls?\b"),
    BABY: re.compile(
        r"\b(?:baby(?!\s*(?:pink|blue|doll|soft|green|yellow|lemon|powder|oil))|babies|infants?|newborn|toddlers?)\b"
    ),
    KIDS: re.compile(r"\b(?:kids?|childrens?|children)\b"),
    UNISEX: re.compile(r"\bunisex\b"),
}

CATEGORY_PREFIX_REGEXES = {
    "women": re.compile(r"^(?:Womens|Maternity)(?=[A-Z_]|$)"),
    "men": re.compile(r"^Mens(?=[A-Z_]|$)"),
    "boys": re.compile(r"^Boys(?=[A-Z_]|$)"),
    "girls": re.compile(r"^Girls(?=[A-Z_]|$)"),
    BABY: re.compile(r"^Baby(?=[A-Z_]|$)"),
}

FABRIC_ALIASES = {"woolen": "wool"}
FABRIC_WORDS = [
    "cotton", "polyester", "silk", "georgette", "denim", "linen", "viscose", "rayon",
    "chiffon", "crepe", "satin", "wool", "leather", "nylon", "velvet", "net", "lycra",
    "fleece", "khadi", "chanderi", "organza", "jacquard", "spandex", "elastane",
    "synthetic", "mesh", "jersey", "microfiber", "twill", "fur",
]
FABRIC_REGEX = re.compile(r"\b(" + "|".join(FABRIC_WORDS + list(FABRIC_ALIASES)) + r")\b")

COLOR_FAMILIES = {
    "black": "black",
    "white": "white", "off white": "white",
    "beige": "beige", "cream": "beige", "khaki": "beige",
    "grey": "grey", "charcoal": "grey", "silver": "grey",
    "blue": "blue", "navy": "blue", "navy blue": "blue", "sky blue": "blue",
    "royal blue": "blue", "dark blue": "blue", "light blue": "blue",
    "turquoise": "teal", "teal": "teal",
    "green": "green", "dark green": "green", "light green": "green", "sea green": "green",
    "mint": "green", "olive": "green",
    "red": "red", "maroon": "red", "wine": "red",
    "pink": "pink", "rani": "pink", "magenta": "pink",
    "orange": "orange", "peach": "orange", "coral": "orange", "rust": "orange",
    "yellow": "yellow", "mustard": "yellow",
    "gold": "metallic",
    "purple": "purple", "violet": "purple", "lavender": "purple",
    "brown": "brown",
    "multicolor": "multicolor",
}


def find_gender_age_words(name: object) -> frozenset[str]:
    if not isinstance(name, str):
        return frozenset()
    text = drop_apostrophes(name.lower())
    return frozenset(group for group, regex in GENDER_WORD_REGEXES.items() if regex.search(text))


def resolve_gender_age_words(groups: frozenset[str]) -> str | None:
    core = set(groups) - {KIDS}
    if BABY in core and core & {"boys", "girls"}:
        core.discard(BABY)
    if len(core) == 1:
        return next(iter(core))
    if not core and KIDS in groups:
        return KIDS
    return None


def extract_gender_age_from_name(name: object) -> str | None:
    return resolve_gender_age_words(find_gender_age_words(name))


def extract_gender_age_from_category(child_category: object) -> str | None:
    if not isinstance(child_category, str):
        return None
    for group, regex in CATEGORY_PREFIX_REGEXES.items():
        if regex.search(child_category):
            return group
    return None


def extract_gender_age_group(name: object, child_category: object) -> str | None:
    groups = find_gender_age_words(name)
    from_name = resolve_gender_age_words(groups)
    from_category = extract_gender_age_from_category(child_category)
    if from_category is None:
        return from_name
    if not groups or from_name == from_category:
        return from_category
    if from_name == KIDS and from_category in KID_GROUPS:
        return from_category
    return None


def list_fabrics_in_name(name: object) -> list[str]:
    if not isinstance(name, str):
        return []
    found = [FABRIC_ALIASES.get(word, word) for word in FABRIC_REGEX.findall(name.lower())]
    return list(dict.fromkeys(found))


def extract_primary_fabric(name: object) -> str | None:
    fabrics = list_fabrics_in_name(name)
    return fabrics[0] if fabrics else None


def map_color_to_family(color: object) -> str | None:
    if not isinstance(color, str):
        return None
    return COLOR_FAMILIES.get(color.lower().strip())


def add_categorical_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["gender_age"] = [
        extract_gender_age_group(name, category)
        for name, category in zip(out["name"], out["child_category"])
    ]
    out["fabric"] = out["name"].map(extract_primary_fabric)
    out["color_family"] = out["color"].map(map_color_to_family)
    return out
