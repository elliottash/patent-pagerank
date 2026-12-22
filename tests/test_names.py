#!/usr/bin/env python3
"""Fixture tests for lib/names.py: bare numbers, series, kinds and labels."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from lib import names  # noqa: E402

# One publication number per series, plus the collision the patch fixes.
CASES = [
    # publication_number      bare        series       kind   is_utility
    ("US-4683202-A",          "4683202",  "utility",   "A",   True),
    ("US-4683202-B1",         "4683202",  "utility",   "B1",  True),
    ("US-0815778-A",          "815778",   "utility",   "A",   True),
    ("US-D815778-S",          "D815778",  "design",    "S",   False),
    ("US-PP4306-P2",          "PP4306",   "plant",     "P2",  False),
    ("US-RE30655-E",          "RE30655",  "reissue",   "E",   False),
    ("US-H2121-H",            "H2121",    "sir",       "H",   False),
    ("US-T990001-I4",         "T990001",  "defensive", "I4",  False),
    ("US-AI120-I3",           "120",      "other",     "I3",  False),
    ("US-X1-I1",              "1",        "other",     "I1",  False),
]


@pytest.mark.parametrize("pub,bare,series,kind,is_util", CASES)
def test_scalar_parsing(pub, bare, series, kind, is_util):
    assert names.bare_number(pub) == bare
    assert names.series_of(pub) == series
    assert names.kind_code(pub) == kind
    assert bool(pd.Series([pub]).pipe(names.is_utility_series)[0]) is is_util


def test_vectorised_matches_scalar():
    pub = pd.Series([c[0] for c in CASES])
    assert list(names.bare_number_series(pub)) == [c[1] for c in CASES]
    assert list(names.series_series(pub)) == [c[2] for c in CASES]
    assert list(names.kind_series(pub)) == [c[3] for c in CASES]


def test_design_does_not_collide_with_utility():
    """The whole point of patches/patent_names_series_fix.diff."""
    assert names.bare_number("US-D815778-S") != names.bare_number("US-815778-A")
    assert names.bare_number("US-D815778-S") == "D815778"


def test_reexamination_kinds_share_a_bare_number():
    """A, B1, B2, B3, C1 and C2 of one invention collapse to one key."""
    keys = {names.bare_number(f"US-4683202-{k}")
            for k in names.ORDINARY_UTILITY_KINDS}
    assert keys == {"4683202"}


def test_add_name_columns():
    df = pd.DataFrame({"publication_number": [c[0] for c in CASES]})
    out = names.add_name_columns(df)
    assert list(out["bare_number"]) == [c[1] for c in CASES]
    assert list(out["series"]) == [c[2] for c in CASES]
    assert list(out["kind"]) == [c[3] for c in CASES]
    assert list(out["is_utility"]) == [c[4] for c in CASES]
    assert "publication_number" in df.columns and "series" not in df.columns


def test_normalize_key():
    assert names.normalize_key("0815778") == "815778"
    assert names.normalize_key("D815,778") == "D815778"
    assert names.normalize_key("RE 30655") == "RE30655"
    assert names.normalize_key("") is None
    assert names.normalize_key(None) is None


def test_fallback_and_display_labels():
    assert names.fallback_label("US-815778-A") == "US 815,778"
    assert names.fallback_label("US-D815778-S") == "US D815,778"
    assert names.display_patent_id("US-4683202-B1") == "4683202"


def test_label_lookup_prefers_first_map_and_falls_back(tmp_path):
    csv = tmp_path / "labels.csv"
    csv.write_text("patent_number,common_name\nD815778,Design label\n4683202,PCR\n")
    m = names.load_label_map(csv, "patent_number", "common_name")
    assert m == {"D815778": "Design label", "4683202": "PCR"}
    assert names.resolve_label("US-D815778-S", [m]) == "Design label"
    assert names.resolve_label("US-815778-A", [m]) == "US 815,778"


def test_missing_label_file_is_not_an_error(tmp_path):
    assert names.load_label_map(tmp_path / "absent.csv", "a", "b") == {}
