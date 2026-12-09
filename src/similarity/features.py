from __future__ import annotations

import re

import pandas as pd

from similarity.text import lowercase, remove_apostrophes, split_camel_case

COLOR_WORDS = sorted(
    [
        "black", "white", "red", "blue", "green", "yellow", "pink", "purple",
        "orange", "brown", "grey", "gray", "beige", "maroon", "navy", "navy blue",
        "sky blue", "royal blue", "dark blue", "light blue", "olive", "khaki",
        "cream", "gold", "golden", "silver", "peach", "magenta", "violet",
        "turquoise", "teal", "mustard", "wine", "coral", "lavender", "off white",
        "multicolor", "multicolour", "multi-color", "multi-colour", "charcoal",
        "rust", "mint", "rani", "sea green", "dark green", "light green",
    ],
    key=len,
    reverse=True,
)
COLOR_REGEX = re.compile(r"\b(" + "|".join(re.escape(color) for color in COLOR_WORDS) + r")\b")
COLOR_SPELLINGS = {
    "gray": "grey", "golden": "gold", "multicolour": "multicolor",
    "multi-color": "multicolor", "multi-colour": "multicolor",
}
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

KIDS = "kids"
BABY = "baby"
UNISEX = "unisex"
CHILD_GROUPS = frozenset({"boys", "girls", BABY})
GENDER_AGE_WORDS = {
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
GENDER_AGE_CATEGORY_PREFIXES = {
    "women": re.compile(r"^(?:Womens|Maternity)(?=[A-Z_]|$)"),
    "men": re.compile(r"^Mens(?=[A-Z_]|$)"),
    "boys": re.compile(r"^Boys(?=[A-Z_]|$)"),
    "girls": re.compile(r"^Girls(?=[A-Z_]|$)"),
    BABY: re.compile(r"^Baby(?=[A-Z_]|$)"),
}

FABRIC_SPELLINGS = {"woolen": "wool"}
FABRIC_WORDS = [
    "cotton", "polyester", "silk", "georgette", "denim", "linen", "viscose", "rayon",
    "chiffon", "crepe", "satin", "wool", "leather", "nylon", "velvet", "net", "lycra",
    "fleece", "khadi", "chanderi", "organza", "jacquard", "spandex", "elastane",
    "synthetic", "mesh", "jersey", "microfiber", "twill", "fur",
]
FABRIC_REGEX = re.compile(r"\b(" + "|".join(FABRIC_WORDS + list(FABRIC_SPELLINGS)) + r")\b")


def color_from_name(name: object) -> str | None:
    if not isinstance(name, str):
        return None
    match = COLOR_REGEX.search(lowercase(name))
    if not match:
        return None
    return COLOR_SPELLINGS.get(match.group(1), match.group(1))


def color_family(color: object) -> str | None:
    if not isinstance(color, str):
        return None
    return COLOR_FAMILIES.get(lowercase(color).strip())


def gender_age_words_in_name(name: object) -> frozenset[str]:
    if not isinstance(name, str):
        return frozenset()
    text = remove_apostrophes(lowercase(name))
    return frozenset(group for group, pattern in GENDER_AGE_WORDS.items() if pattern.search(text))


def resolve_gender_age_words(groups: frozenset[str]) -> str | None:
    specific = set(groups) - {KIDS}
    if BABY in specific and specific & {"boys", "girls"}:
        specific.discard(BABY)
    if len(specific) == 1:
        return next(iter(specific))
    if not specific and KIDS in groups:
        return KIDS
    return None


def gender_age_from_category(child_category: object) -> str | None:
    if not isinstance(child_category, str):
        return None
    for group, prefix in GENDER_AGE_CATEGORY_PREFIXES.items():
        if prefix.search(child_category):
            return group
    return None


def combine_gender_age(name: object, child_category: object) -> str | None:
    words = gender_age_words_in_name(name)
    from_name = resolve_gender_age_words(words)
    from_category = gender_age_from_category(child_category)
    if from_category is None:
        return from_name
    if not words or from_name == from_category:
        return from_category
    if from_name == KIDS and from_category in CHILD_GROUPS:
        return from_category
    return None


def fabric_from_name(name: object) -> str | None:
    if not isinstance(name, str):
        return None
    match = FABRIC_REGEX.search(lowercase(name))
    if not match:
        return None
    return FABRIC_SPELLINGS.get(match.group(1), match.group(1))


def build_embedding_text(name: pd.Series, brand: pd.Series, child_category: pd.Series) -> pd.Series:
    category_words = child_category.fillna("").map(split_camel_case)
    return (name + ". " + brand.fillna("") + ". " + category_words).str.strip(" .")


def add_features(products: pd.DataFrame) -> pd.DataFrame:
    products = products.copy()
    products["color"] = products["name"].map(color_from_name)
    products["color_family"] = products["color"].map(color_family)
    products["gender_age"] = [combine_gender_age(name, category) for name, category in zip(products["name"], products["child_category"])]
    products["fabric"] = products["name"].map(fabric_from_name)
    products["text"] = build_embedding_text(products["name"], products["brand"], products["child_category"])
    return products
