"""Dataset-agnostic text normalisation for building comparison keys.

A *key* is a cleaned copy of a text column used only to decide whether two
values are "the same" ("Women's  Kurta" and "womens kurta" get one key).
Keys never replace the original columns: the API and the embedding model
keep reading the original text.

Design:
  * A *step* is a tiny pure function str -> str that does one thing.
  * A `Normalizer` is an ordered list of steps. Blank or non-string input
    gives None, so "unknown" stays unknown instead of becoming "".
  * Steps are registered by name in `STEPS`, so a pipeline can be written
    as a list of names (and later come from config, for another dataset).
  * `add_keys` applies Normalizers to DataFrame columns. Nothing in this
    module knows about Amazon, products or column names.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Iterable, Mapping

import pandas as pd

Step = Callable[[str], str]

_APOSTROPHES = re.compile(r"['’‘`´]")  # ' ’ ‘ ` ´
_NOT_WORD = re.compile(r"[\W_]+")                     # anything but letters/digits
_SPACES = re.compile(r"\s+")


# ---------- steps: one tiny transformation each ----------

def strip_spaces(s: str) -> str:
    """Remove leading and trailing whitespace."""
    return s.strip()


def collapse_spaces(s: str) -> str:
    """Any run of whitespace becomes one space; ends are trimmed."""
    return _SPACES.sub(" ", s).strip()


def lowercase(s: str) -> str:
    """Case-insensitive comparison: 'Kurta' == 'kurta'."""
    return s.lower()


def unicode_nfkc(s: str) -> str:
    """Fold look-alike characters (full-width letters, ligatures) to plain ones."""
    return unicodedata.normalize("NFKC", s)


def strip_accents(s: str) -> str:
    """'café' -> 'cafe'. Off by default: not needed for the Amazon data."""
    decomposed = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def strip_non_ascii(s: str) -> str:
    return s.encode("ascii", "ignore").decode("ascii")


def drop_apostrophes(s: str) -> str:
    """Delete apostrophes without leaving a gap: "women's" -> "womens"."""
    return _APOSTROPHES.sub("", s)


def punctuation_to_space(s: str) -> str:
    """Every non-letter, non-digit character becomes a space: 'T-Shirt/Top' -> 'T Shirt Top'."""
    return _NOT_WORD.sub(" ", s)


def alphanumeric_only(s: str) -> str:
    """Keep letters and digits only: 'aruna fashions' and 'Aruna-Fashions' -> 'arunafashions'."""
    return _NOT_WORD.sub("", s)


STEPS: dict[str, Step] = {
    f.__name__: f
    for f in (
        strip_spaces, collapse_spaces, lowercase, unicode_nfkc, strip_accents, strip_non_ascii,
        drop_apostrophes, punctuation_to_space, alphanumeric_only,
    )
}


# ---------- pipeline ----------

class Normalizer:
    """Apply steps in order. Blank or non-string input returns None.

    >>> Normalizer(["lowercase", "alphanumeric_only"])("Aruna-Fashions")
    'arunafashions'
    """

    def __init__(self, steps: Iterable[Step | str]):
        resolved: list[Step] = []
        for step in steps:
            if isinstance(step, str):
                if step not in STEPS:
                    raise ValueError(f"Unknown normalisation step '{step}'. Known: {sorted(STEPS)}")
                step = STEPS[step]
            resolved.append(step)
        self.steps: tuple[Step, ...] = tuple(resolved)

    def __call__(self, value: object) -> str | None:
        if not isinstance(value, str):
            return None
        for step in self.steps:
            value = step(value)
        return value or None

    def __repr__(self) -> str:
        return f"Normalizer({[s.__name__ for s in self.steps]})"


# ---------- presets (order matters) ----------

# Free text such as product names: keep word boundaries, ignore case and punctuation.
# Digits are kept on purpose: "Pack of 2" and "Pack of 3" must stay different.
TEXT_KEY = Normalizer([
    "unicode_nfkc", "lowercase", "drop_apostrophes", "punctuation_to_space", "collapse_spaces",
])

# Short identifiers such as brands: spacing and punctuation variants become one value.
IDENTIFIER_KEY = Normalizer(["unicode_nfkc", "lowercase", "alphanumeric_only"])


def add_keys(df: pd.DataFrame, specs: Mapping[str, tuple[str, Normalizer]]) -> pd.DataFrame:
    """Return a copy of `df` with one new key column per spec.

    specs = {new_column: (source_column, Normalizer)}
    The source columns are left untouched.
    """
    out = df.copy()
    for new_col, (source_col, normalizer) in specs.items():
        out[new_col] = df[source_col].map(normalizer)
    return out
