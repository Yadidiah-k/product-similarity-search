import re
import unicodedata

APOSTROPHES = re.compile(r"['’‘`´]")
NON_ALPHANUMERIC = re.compile(r"[\W_]+")
WHITESPACE = re.compile(r"\s+")


def unify_characters(text: str) -> str:
    return unicodedata.normalize("NFKC", text)


def lowercase(text: str) -> str:
    return text.lower()


def remove_commas(text: str) -> str:
    return text.replace(",", "")


def remove_apostrophes(text: str) -> str:
    return APOSTROPHES.sub("", text)


def replace_punctuation_with_spaces(text: str) -> str:
    return NON_ALPHANUMERIC.sub(" ", text)


def remove_non_alphanumeric(text: str) -> str:
    return NON_ALPHANUMERIC.sub("", text)


def collapse_spaces(text: str) -> str:
    return WHITESPACE.sub(" ", text).strip()


def split_camel_case(text: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", " ", text)


def none_if_empty(text: str) -> str | None:
    return text or None
