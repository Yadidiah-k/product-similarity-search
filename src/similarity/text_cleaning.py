from __future__ import annotations

import re
import unicodedata
from collections import Counter

import pandas as pd

from similarity.config import Settings
from similarity.normalize import strip_accents, strip_non_ascii

PUNCTUATION_REPLACEMENTS = str.maketrans({
    "\u2019": "'", "\u2018": "'", "\u00b4": "'", "`": "'",
    "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-",
    "\u2026": " ",
    "\u00a0": " ",
    "\u00ae": "", "\u2122": "", "\u00a9": "",
})

SIZE_RANGE_REGEX = re.compile(r"(?<![A-Za-z0-9])(?:XXS|XS|S|M|L|XL|XXL|[2-9]XL)\s*(?:-|to)\s*(?:XS|S|M|L|XL|XXL|\d{1,2}XL)(?![A-Za-z0-9])")
FREE_SIZE_REGEX = re.compile(r"(?i)(?<![A-Za-z0-9])(?:free|one)\s*size(?![A-Za-z0-9])")
SIZE_PHRASE_REGEX = re.compile(r"(?i)size[\s:\-]*(?:XXS|XS|XXXL|XXL|XL|[2-9]XL|S|M|L|small|medium|large|\d{1,3})(?![A-Za-z0-9])")
SIZE_DELIMITED_REGEX = re.compile(
    r"(?<![A-Za-z0-9'])(?:XXS|XS|XXXL|XXL|XL|[2-9]XL|X-Large|XX-Large|XXX-Large|[2-9]X-Large|Small|Medium|Large|[SML])"
    r"(?=\s*(?:[,)\]_/|]|$))"
)
AGE_RANGE_REGEX = re.compile(r"(?i)\b\d+\s*(?:-|to)\s*\d+\s*(?:years?|yrs?|months?)\b|\b\d+\s*(?:years?|yrs?|months?)\b")
PACK_REGEX = re.compile(r"(?i)\(?\b(?:pack|set)\s*of\s*(\d+)\)?|\b(\d+)\s*-?\s*pack\b")
CODE_TOKEN_REGEX = re.compile(r"[A-Za-z0-9]+(?:[-./][A-Za-z0-9]+)*")
EMPTY_BRACKETS_REGEX = re.compile(r"[\(\[]\s*[,;_/\-\s]*[\)\]]")
BRACKET_NUMBER_REGEX = re.compile(r"[\(\[]\s*(\d{3,7})\s*[\)\]]")
BRACKET_PADDING_REGEX = re.compile(r"([\(\[])[\s,;]+|[\s,;]+([\)\]])")
LEADING_TRAILING_JUNK_REGEX = re.compile(r"^[\s,;:_/\-|.]+|[\s,;:_/\-|]+$")
REPEATED_SEPARATOR_REGEX = re.compile(r"\s*([,;|])(?:\s*[,;|])+")
CAMEL_CASE_BOUNDARY_REGEX = re.compile(r"(?<!^)(?=[A-Z])")
MOJIBAKE_MARKERS = ("\u00c3", "\u00c2", "\u00e2\u20ac", "\u00e2\u0080")


def repair_mojibake(text: str) -> str:
    if not any(marker in text for marker in MOJIBAKE_MARKERS):
        return text
    try:
        repaired = text.encode("cp1252").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text
    return repaired


def repair_text(text: object) -> str | None:
    if not isinstance(text, str):
        return None
    repaired = repair_mojibake(text)
    repaired = unicodedata.normalize("NFKC", repaired).translate(PUNCTUATION_REPLACEMENTS)
    repaired = strip_non_ascii(strip_accents(repaired))
    return re.sub(r"\s+", " ", repaired).strip() or None


def is_code_candidate(token: str) -> bool:
    has_letter = any(ch.isalpha() for ch in token)
    has_digit = any(ch.isdigit() for ch in token)
    digits_only_long = token.isdigit() and len(token) >= 8
    return (has_letter and has_digit and len(token) >= 5) or digits_only_long


def list_code_candidates(text: str) -> list[str]:
    return [token for token in CODE_TOKEN_REGEX.findall(text) if is_code_candidate(token)]


def count_candidate_document_frequency(texts: pd.Series) -> Counter:
    frequency: Counter = Counter()
    for text in texts.dropna():
        frequency.update({token.lower() for token in list_code_candidates(text)})
    return frequency


def keep_plain_words_of_token(token: str) -> str:
    kept = [part for part in re.split(r"[-./]", token) if part.isalpha() and len(part) >= 4 and not part.isupper()]
    return " ".join(kept)


def remove_model_codes(text: str, document_frequency: Counter, max_products: int) -> tuple[str, list[str]]:
    codes: list[str] = []

    def replace_token(match: re.Match) -> str:
        token = match.group(0)
        if is_code_candidate(token) and document_frequency[token.lower()] <= max_products:
            codes.append(token)
            return keep_plain_words_of_token(token)
        return token

    return CODE_TOKEN_REGEX.sub(replace_token, text), codes


def extract_sizes(text: str) -> tuple[str, list[str]]:
    sizes: list[str] = []
    for regex in (SIZE_RANGE_REGEX, FREE_SIZE_REGEX, SIZE_PHRASE_REGEX, AGE_RANGE_REGEX, SIZE_DELIMITED_REGEX):
        sizes.extend(match.group(0).strip() for match in regex.finditer(text))
        text = regex.sub(" ", text)
    return text, sizes


def extract_pack_count(text: str) -> tuple[str, int | None]:
    match = PACK_REGEX.search(text)
    if not match:
        return text, None
    count = int(match.group(1) or match.group(2))
    return PACK_REGEX.sub(" ", text), count


def tidy_leftovers(text: str) -> str:
    text = EMPTY_BRACKETS_REGEX.sub(" ", text)
    text = text.replace("_", " ")
    text = BRACKET_NUMBER_REGEX.sub(" ", text)
    text = BRACKET_PADDING_REGEX.sub(lambda m: m.group(1) or m.group(2), text)
    text = EMPTY_BRACKETS_REGEX.sub(" ", text)
    text = REPEATED_SEPARATOR_REGEX.sub(r"\1", text)
    text = re.sub(r"\s+", " ", text)
    text = LEADING_TRAILING_JUNK_REGEX.sub("", text)
    return EMPTY_BRACKETS_REGEX.sub("", text).strip()


def split_product_name(name: object, document_frequency: Counter, max_products: int) -> dict[str, object]:
    repaired = repair_text(name)
    if repaired is None:
        return {"name_clean": None, "size_tokens": None, "model_codes": None, "pack_count": None}
    without_codes, codes = remove_model_codes(repaired, document_frequency, max_products)
    without_sizes, sizes = extract_sizes(without_codes)
    without_pack, pack_count = extract_pack_count(without_sizes)
    cleaned = tidy_leftovers(without_pack)
    if len(cleaned.split()) < 2:
        cleaned = repaired
    return {
        "name_clean": cleaned,
        "size_tokens": "|".join(sizes) or None,
        "model_codes": "|".join(codes) or None,
        "pack_count": pack_count,
    }


def build_embedding_text(name_clean: pd.Series, brand: pd.Series, child_category: pd.Series) -> pd.Series:
    category_words = child_category.fillna("").str.replace(CAMEL_CASE_BOUNDARY_REGEX, " ", regex=True)
    return (name_clean.fillna("") + ". " + brand.fillna("") + ". " + category_words).str.strip(" .")


def add_text_columns(table: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    repaired = table["name"].map(repair_text)
    frequency = count_candidate_document_frequency(repaired)
    parts = pd.DataFrame(
        [split_product_name(name, frequency, settings.code_max_products) for name in table["name"]],
        index=table.index,
    )
    out = table.assign(
        name_clean=parts["name_clean"],
        size_tokens=parts["size_tokens"],
        model_codes=parts["model_codes"],
        pack_count=parts["pack_count"].astype("Int64"),
    )
    out["text_clean"] = build_embedding_text(out["name_clean"], out["brand"].map(repair_text), out["child_category"])
    return out
