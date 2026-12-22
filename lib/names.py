#!/usr/bin/env python3
"""names.py - US publication-number parsing and human-readable labels.

What this module computes
-------------------------
1. ``bare_number`` : the bare US patent number of a DOCDB publication number,
   with leading zeros and the trailing kind code stripped and the SERIES letter
   kept. This is the series-preserving convention of the audit patch
   ``./patches/patent_names_series_fix.diff``, written against
   ``lib/patent_names.py``. The repository's own ``_BARE_RE`` discards the
   series letter, so the 2018 design patent ``US-D815778-S`` collides with the
   1906 utility patent ``US-815778-A``. Keeping the letter removes the
   collision while still mapping ``US-4683202-A`` and ``US-4683202-B1`` to the
   same key, which is what the invention-level collapse needs.
2. ``series`` and ``is_utility`` : the document series of a publication number.
   A publication number is ordinary utility exactly when the character after
   ``US-`` is a digit. That is the rule the audit's universe check used
   and the rule ``scripts/23_mariani_rescaling.py`` uses through its
   ``^US-(?:D|PP|RE|H|T)\\d`` exclusion. On the V2 node set it yields
   11,097,981 ordinary-utility nodes of 12,017,632.
3. ``kind_code`` : the DOCDB kind code, the text after the last hyphen.
4. Label lookup from the repository's crosswalk CSVs, keyed on the
   series-preserving bare number, with the ``US 815,778`` / ``US D815,778``
   fallback of the patch.

Paper exhibits served: every exhibit that prints a patent number or a patent
name (Table 4, Tables 2, A.2, A.5, A.6, A.7, Figure 5) and the
invention-level collapse behind Figure 3's 207-of-245 match count.

Functions take and return pandas objects; the scalar helpers accept anything
str() accepts.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402

# Series prefixes that appear on US grant publication numbers.
SERIES_PREFIX = {
    "D": "design",
    "PP": "plant",
    "RE": "reissue",
    "H": "sir",
    "T": "defensive",
}
SERIES_VALUES = ("utility", "design", "plant", "reissue", "sir", "defensive", "other")

# Kind codes that denote an ordinary utility grant of the same invention.
# A, B1, B2 are the three kinds that make up 11.09M of the V2 utility nodes;
# B3, C1, C2 are the re-examination certificates that share a bare number with
# an A or a B. The invention-level collapse merges exactly these.
ORDINARY_UTILITY_KINDS = ("A", "B1", "B2", "B3", "C1", "C2")

_BARE_RE = re.compile(r"^US-(D|PP|RE|H|T)?0*([A-Z]*\d+)-")
_SERIES_RE = re.compile(r"^(D|PP|RE|H|T)?0*(\d+)$")
_PREFIX_RE = r"^US-([A-Z]+)?"
_KIND_RE = r"-([A-Z0-9]+)$"


# ---------------------------------------------------------------- scalar API

def normalize_key(text: object) -> str | None:
    """Normalize a crosswalk key such as ``D815778`` or ``0815778``.

    Returns the series letter (if any) followed by the unpadded digits, or
    None when the input carries no digits.
    """
    raw = ("" if text is None else str(text)).strip().upper().replace(",", "")
    raw = re.sub(r"[^A-Z0-9]", "", raw)
    m = _SERIES_RE.match(raw)
    if m:
        return (m.group(1) or "") + m.group(2)
    digits = re.sub(r"\D", "", raw).lstrip("0")
    return digits or None


def bare_number(pub: object) -> str | None:
    """Bare US patent number of one publication number, series letter kept.

    ``US-D815778-S`` -> ``"D815778"``; ``US-815778-A`` -> ``"815778"``;
    ``US-4683202-B1`` -> ``"4683202"``.
    """
    text = "" if pub is None else str(pub)
    m = _BARE_RE.match(text)
    if m:
        prefix = m.group(1) or ""
        digits = re.sub(r"^[A-Z]+", "", m.group(2)).lstrip("0")
        return (prefix + digits) if digits else None
    return normalize_key(text)


def series_of(pub: object) -> str:
    """Document series of one publication number, one of SERIES_VALUES."""
    m = re.match(_PREFIX_RE, "" if pub is None else str(pub))
    if m is None:
        return "other"
    prefix = m.group(1)
    if not prefix:
        return "utility"
    return SERIES_PREFIX.get(prefix, "other")


def kind_code(pub: object) -> str | None:
    """DOCDB kind code of one publication number, or None."""
    m = re.search(_KIND_RE, "" if pub is None else str(pub))
    return m.group(1) if m else None


def display_patent_id(pub: object) -> str:
    """Patent number as the paper prints it, e.g. ``4683202`` or ``D815778``."""
    b = bare_number(pub)
    return b if b is not None else str(pub)


def fallback_label(pub: object) -> str:
    """``US 815,778`` / ``US D815,778`` when no crosswalk entry exists."""
    b = bare_number(pub)
    if b is None:
        return str(pub)
    m = _SERIES_RE.match(b)
    if not m:
        return str(pub)
    return f"US {(m.group(1) or '')}{int(m.group(2)):,}"


# ------------------------------------------------------------ vectorised API

def bare_number_series(pub: pd.Series) -> pd.Series:
    """Vectorised ``bare_number`` over a pandas Series of publication numbers."""
    s = pub.astype("string")
    parts = s.str.extract(_BARE_RE)
    prefix = parts[0].fillna("")
    digits = parts[1].str.replace(r"^[A-Z]+", "", regex=True).str.lstrip("0")
    out = (prefix + digits).where(digits.notna() & (digits != ""))
    # Rows the DOCDB pattern did not match fall back to the scalar normalizer.
    miss = out.isna()
    if bool(miss.any()):
        out.loc[miss] = s.loc[miss].map(normalize_key)
    return out


def series_series(pub: pd.Series) -> pd.Series:
    """Vectorised ``series_of``. Returns a pandas categorical over SERIES_VALUES."""
    prefix = pub.astype("string").str.extract(_PREFIX_RE, expand=False).fillna("")
    out = prefix.map(lambda p: "utility" if p == "" else SERIES_PREFIX.get(p, "other"))
    return pd.Categorical(out, categories=SERIES_VALUES)


def kind_series(pub: pd.Series) -> pd.Series:
    """Vectorised ``kind_code``."""
    return pub.astype("string").str.extract(_KIND_RE, expand=False)


def is_utility_series(pub: pd.Series) -> pd.Series:
    """True exactly when the character after ``US-`` is a digit."""
    return pub.astype("string").str.match(r"^US-\d").fillna(False).to_numpy(dtype=bool)


def add_name_columns(df: pd.DataFrame, col: str = "publication_number") -> pd.DataFrame:
    """Add ``bare_number``, ``series``, ``kind`` and ``is_utility`` to ``df``."""
    out = df.copy()
    pub = out[col]
    out["bare_number"] = bare_number_series(pub)
    out["series"] = series_series(pub)
    out["kind"] = kind_series(pub)
    out["is_utility"] = is_utility_series(pub)
    return out


# ------------------------------------------------------------- label lookup

def load_label_map(path: Path, key_col: str, value_col: str) -> dict[str, str]:
    """Read one crosswalk CSV into ``{bare number: label}``.

    Returns an empty dict when the file is absent or is an online-only cloud
    placeholder with no local bytes. Several of the repository's label CSVs
    (``invention_names.csv``, ``popular_labels.csv``, ``exhibit_titles.csv``)
    are placeholders on this machine, which is why every caller must tolerate
    an empty map.
    """
    try:
        if not Path(path).exists():
            return {}
        df = pd.read_csv(path, dtype=str)
    except (OSError, ValueError, pd.errors.ParserError):
        return {}
    if key_col not in df.columns or value_col not in df.columns:
        return {}
    df = df.dropna(subset=[key_col, value_col]).copy()
    df["_key"] = df[key_col].map(normalize_key)
    df = df[df["_key"].notna()].drop_duplicates("_key", keep="last")
    return dict(zip(df["_key"], df[value_col].astype(str)))


def resolve_label(pub: object, maps: list[dict[str, str]], max_len: int = 46) -> str:
    """First label found for ``pub`` across ``maps``, else the US-number fallback."""
    key = bare_number(pub)
    if key is not None:
        for m in maps:
            name = m.get(key)
            if name:
                name = re.sub(r"\s+", " ", str(name)).strip()
                if len(name) > max_len:
                    name = name[: max_len - 1].rstrip() + "…"
                return name
    return fallback_label(pub)


# ------------------------------------------------- display names for Figure 5
# The four crosswalk CSVs in data/external, in the precedence order the
# audit used to produce the reference exhibit
# `exhibits/fig_5_focal_citers.csv`. The first layer that has an entry
# for a patent's bare number wins.
LABEL_SOURCES = (
    ("popular_labels.csv", "patent_number", "subject_matter"),
    ("popular_names.csv", "patent_number", "common_name"),
    ("invention_names.csv", "patent_number", "common_name"),
    ("exhibit_titles.csv", "patent_number", "title"),
)


def label_maps(ext_dir: Path) -> list[dict[str, str]]:
    """Load the four label crosswalks from ``ext_dir`` in precedence order.

    Any file that is absent or is an online-only cloud placeholder contributes an
    empty map, so the caller always gets four maps and never raises.
    """
    return [load_label_map(Path(ext_dir) / fn, key, val)
            for fn, key, val in LABEL_SOURCES]


def resolve_display_name(pub: object, maps: list[dict[str, str]],
                         max_len: int = 46) -> str:
    """Display label of one publication number, as Figure 5 prints it.

    Differs from ``resolve_label`` in the cleaning it applies to a crosswalk
    hit: HTML entities are unescaped and a trailing full stop is dropped, which
    is what the audit did when it wrote the reference table
   . The fallback is the same series-aware ``US D815,778`` form.
    """
    import html as _html

    key = bare_number(pub)
    if key is not None:
        for m in maps:
            val = m.get(key)
            if isinstance(val, str) and val.strip():
                name = re.sub(r"\s+", " ", _html.unescape(val).strip().rstrip("."))
                if len(name) > max_len:
                    name = name[: max_len - 1].rstrip() + "…"
                return name
    return fallback_label(pub)


# ------------------------------------------------- exhibit label resolution
#
# The repository resolves a display name for a patent through four crosswalk
# CSVs in `data/external/`, in a fixed priority order (`lib/patent_names.py`
# lines 57-92). Tables 2, 5, A.5, A.6 and A.7 all print those labels, so
# the package needs the same lookup. It is reimplemented here rather than
# imported, and it is keyed on the series-preserving bare number of
# `bare_number` above, so a design patent can no longer pick up the label of the
# utility patent that shares its digits.

CROSSWALK_LAYERS = (
    # (file name, value column, layer name)
    ("popular_labels.csv", "subject_matter", "labels"),
    ("popular_labels.csv", "product", "product"),
    ("popular_names.csv", "common_name", "popular"),
    ("invention_names.csv", "common_name", "invention"),
    ("exhibit_titles.csv", "title", "titles"),
)

# The order `lib/patent_names.py:resolve_name` searches. "product" is not a
# display name and is reached only through `resolve_product`.
NAME_PRIORITY = ("labels", "popular", "invention", "titles")


def _tidy(value: object, max_len: int, ellipsis: str) -> str:
    """Collapse whitespace, unescape entities, drop a trailing period, truncate."""
    import html as _html

    text = _html.unescape(str(value)).strip().rstrip(".")
    text = re.sub(r"\s+", " ", text)
    if len(text) > max_len:
        text = text[: max_len - len(ellipsis)].rstrip() + ellipsis
    return text


def load_resolver(ext_dir: Path | str | None = None) -> dict[str, dict[str, str]]:
    """Load the repository's label crosswalks into ``{layer: {bare number: label}}``.

    ``ext_dir`` defaults to ``data/external``. Any file that is absent or
    is an online-only cloud placeholder yields an empty layer, so every caller has to
    tolerate a missing label; `resolve_name` falls back to ``US <number>``.
    """
    if ext_dir is None:
        ext_dir = config.EXT
    ext_dir = Path(ext_dir)
    return {layer: load_label_map(ext_dir / fname, "patent_number", col)
            for fname, col, layer in CROSSWALK_LAYERS}


def resolve_name(pub: object, maps: dict[str, dict[str, str]],
                 max_len: int = 46) -> str:
    """Display name of one patent, in the repository's crosswalk priority order.

    Reproduces `REPO/lib/patent_names.py:resolve_name`: the general-audience
    label, then the curated popular name, then the hand-curated invention name,
    then the BigQuery title, then ``US 4,683,202``. Long labels are truncated
    with a single ellipsis character, as the repository truncates them.
    """
    key = bare_number(pub)
    if key is None:
        return str(pub)
    for layer in NAME_PRIORITY:
        val = maps.get(layer, {}).get(key)
        if isinstance(val, str) and val.strip():
            return _tidy(val, max_len, "…")
    return fallback_label(pub)


def resolve_product(pub: object, maps: dict[str, dict[str, str]],
                    max_len: int = 46) -> str:
    """Product column of ``popular_labels.csv`` for one patent, or an empty string."""
    key = bare_number(pub)
    if key is None:
        return ""
    val = maps.get("product", {}).get(key)
    if isinstance(val, str) and val.strip():
        return _tidy(val, max_len, "…")
    return ""


def clean_title(value: object, max_chars: int = 46) -> str:
    """Tidy a BigQuery patent title for Tables A.5 to A.7.

    This is the convention the original research script 25_mariani_top_patent_tables.py uses
    for those three tables and it differs from `resolve_name` in two ways that
    are visible in the printed exhibits: a lower-cased first character is
    capitalised, and an over-long title is truncated with three ASCII periods
    rather than with an ellipsis character.
    """
    if value is None or (isinstance(value, float) and value != value):
        return ""
    text = _tidy(value, 10 ** 9, "")
    if text[:1].islower():
        text = text[0].upper() + text[1:]
    if len(text) > max_chars:
        text = text[: max_chars - 3].rstrip() + "..."
    return text


def load_bq_titles(paths) -> dict[str, str]:
    """``{publication_number: BigQuery title}`` from the repository's title caches.

    Tables A.5 to A.7 name patents from these caches when no curated label
    exists. A cache that is absent contributes nothing.
    """
    out: dict[str, str] = {}
    for path in paths:
        p = Path(path)
        if not p.exists():
            continue
        try:
            d = pd.read_parquet(p, columns=["publication_number", "title"])
        except (OSError, ValueError, KeyError):
            continue
        out.update(dict(zip(d["publication_number"].astype(str),
                            d["title"].astype(str))))
    return out


def load_significant_patents(path: Path | str) -> set[str]:
    """Bare numbers of the Strumsky and Lobo (2015) significant-patent list.

    Tables A.5 to A.7 mark a patent on this list with ``(*)`` after its title.
    the original research script 25_mariani_top_patent_tables.py matches it by enumerating
    the kind codes A, A1, A2, B1, B2 and E for every number, which misses any
    other kind. Matching on the series-preserving bare number instead is exact
    and kind-independent. Returns an empty set when the file is absent.
    """
    p = Path(path)
    if not p.exists():
        return set()
    df = pd.read_csv(p, dtype=str)
    col = next((c for c in df.columns
                if "patent" in c.lower() or "number" in c.lower()), df.columns[0])
    keys = {normalize_key(v) for v in df[col].dropna()}
    return {k for k in keys if k}


# Crosswalk layering for Tables A.5 to A.7, in the order
# the original research script 25_mariani_top_patent_tables.py applies it: a later file wins,
# so a curated popular name beats a hand-curated invention name, which beats the
# static BigQuery title export. `popular_labels.csv` is deliberately absent; the
# Mariani tables never used it.
MARIANI_CROSSWALKS = (
    ("exhibit_titles.csv", "title"),
    ("invention_names.csv", "common_name"),
    ("popular_names.csv", "common_name"),
)


def mariani_label_map(ext_dir: Path | str | None = None) -> dict[str, str]:
    """``{bare number: label}`` for Tables A.5 to A.7, layered as above."""
    if ext_dir is None:
        ext_dir = config.EXT
    ext_dir = Path(ext_dir)
    out: dict[str, str] = {}
    for fname, col in MARIANI_CROSSWALKS:
        out.update(load_label_map(ext_dir / fname, "patent_number", col))
    return out


def mariani_label(pub: object, by_number: dict[str, str],
                  by_publication: dict[str, str], max_chars: int = 46) -> str:
    """Display label for one row of Tables A.5 to A.7.

    The curated crosswalk label first, then the cached BigQuery title of that
    exact publication, then an explicit placeholder. The result is tidied by
    `clean_title`, so it is capitalised and truncated with three periods.
    """
    key = bare_number(pub)
    label = by_number.get(key) if key is not None else None
    if not label:
        label = by_publication.get(str(pub))
    return clean_title(label or "[title unavailable]", max_chars)
