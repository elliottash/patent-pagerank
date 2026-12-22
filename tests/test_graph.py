"""Fixture tests for lib/graph.py.

All inputs are synthetic and every case is small enough to check by hand. The
tests cover the V2 edge predicate, the kind-code parser on every series, the
series-prefix fix that keeps design and utility numbers apart, and the
invention-level collapse.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib import graph  # noqa: E402


# ------------------------------------------------------------- edge predicate

@pytest.mark.parametrize("pub, expected", [
    ("US-3061192-A", True),        # ordinary utility grant
    ("US-4683202-B1", True),       # grant with a pre-grant publication
    ("US-D815778-S", True),        # design grant
    ("US-PP12345-P2", True),       # plant grant
    ("US-RE34567-E", True),        # reissue
    ("US-H1234-H", True),          # statutory invention registration
    ("US-T100001-I4", True),       # defensive publication
    ("US-20050123456-A1", False),  # pre-grant application
    ("US-20260123456-A1", False),  # pre-grant application, 2026 series
    ("EP-1234567-A1", False),      # not a US publication
    ("WO-2005123456-A1", False),
    (None, False),
])
def test_is_us_grant(pub, expected):
    assert graph.is_us_grant(pub) is expected


def test_application_predicate_does_not_catch_short_numbers():
    # US-2004262-A is a 1935 utility grant, not a 2004 application: the
    # application pattern needs at least seven digits after "20".
    assert graph.is_us_grant("US-2004262-A") is True
    assert graph.is_us_grant("US-2004262789-A1") is False


def test_edge_predicate_sql_mentions_both_endpoints():
    sql = graph.edge_predicate_sql("c", "t")
    assert "starts_with(c, 'US-')" in sql
    assert "starts_with(t, 'US-')" in sql
    assert "c <> t" in sql
    assert sql.count("US-20[0-9]{7,}-") == 2


def test_edge_predicate_matches_python_predicate_on_duckdb():
    duckdb = pytest.importorskip("duckdb")
    pubs = ["US-3061192-A", "US-D815778-S", "US-20050123456-A1",
            "EP-1234567-A1", "US-4683202-B1", "US-2004262-A"]
    rows = [(a, b) for a in pubs for b in pubs]
    con = duckdb.connect()
    con.execute("CREATE TABLE e(c VARCHAR, t VARCHAR)")
    con.executemany("INSERT INTO e VALUES (?, ?)", rows)
    kept = set(con.execute(
        f"SELECT c, t FROM e WHERE {graph.edge_predicate_sql('c', 't')}"
    ).fetchall())
    expected = {(a, b) for a, b in rows
                if graph.is_us_grant(a) and graph.is_us_grant(b) and a != b}
    assert kept == expected


# --------------------------------------------------------- kind-code parsing

@pytest.mark.parametrize("pub, bare, series, kind, util", [
    ("US-3061192-A", "3061192", "utility", "A", True),
    ("US-4683202-B1", "4683202", "utility", "B1", True),
    ("US-7674650-B2", "7674650", "utility", "B2", True),
    ("US-0815778-A", "815778", "utility", "A", True),     # leading zeros stripped
    ("US-D815778-S", "D815778", "design", "S", False),
    ("US-PP12345-P2", "PP12345", "plant", "P2", False),
    ("US-RE34567-E", "RE34567", "reissue", "E", False),
    ("US-H1234-H", "H1234", "sir", "H", False),
    ("US-T100001-I4", "T100001", "defensive", "I4", False),
    ("US-3061192-C1", "3061192", "utility", "C1", True),  # reexam certificate
    ("US-NOTANUMBER", None, "other", None, False),
])
def test_parse_publication_number(pub, bare, series, kind, util):
    got = graph.parse_publication_number(pub)
    assert got == {"bare_number": bare, "series": series, "kind": kind,
                   "is_utility": util}


def test_every_series_value_is_reachable():
    covered = {graph.parse_publication_number(p)["series"] for p in [
        "US-1-A", "US-D1-S", "US-PP1-P2", "US-RE1-E", "US-H1-H", "US-T1-I4",
        "US-junk",
    ]}
    assert covered == set(graph.SERIES_VALUES)


def test_series_prefix_prevents_design_utility_collision():
    design = graph.parse_publication_number("US-D815778-S")["bare_number"]
    utility = graph.parse_publication_number("US-815778-A")["bare_number"]
    assert design != utility
    assert (design, utility) == ("D815778", "815778")


def test_parse_publication_numbers_is_vectorised():
    pubs = pd.Series(["US-3061192-A", "US-D815778-S", "US-junk"])
    out = graph.parse_publication_numbers(pubs)
    assert list(out["series"]) == ["utility", "design", "other"]
    assert list(out["kind"].fillna("")) == ["A", "S", ""]
    assert list(out["is_utility"]) == [True, False, False]
    assert list(out["bare_number"].fillna("")) == ["3061192", "D815778", ""]


def test_node_columns_sql_agrees_with_python():
    duckdb = pytest.importorskip("duckdb")
    pubs = ["US-3061192-A", "US-4683202-B1", "US-D815778-S", "US-PP12345-P2",
            "US-RE34567-E", "US-H1234-H", "US-T100001-I4", "US-0815778-A",
            "US-junk"]
    con = duckdb.connect()
    con.execute("CREATE TABLE n(publication_number VARCHAR)")
    con.executemany("INSERT INTO n VALUES (?)", [(p,) for p in pubs])
    got = con.execute(
        f"SELECT publication_number, "
        f"{graph.node_columns_sql('publication_number')} FROM n"
    ).fetchdf().set_index("publication_number")
    for p in pubs:
        want = graph.parse_publication_number(p)
        row = got.loc[p]
        assert (row["bare_number"] if pd.notna(row["bare_number"]) else None) \
            == want["bare_number"], p
        assert row["series"] == want["series"], p
        assert (row["kind"] if pd.notna(row["kind"]) else None) == want["kind"], p
        assert bool(row["is_utility"]) == want["is_utility"], p


# ------------------------------------------------------ invention collapse

def _nodes(pubs):
    frame = pd.DataFrame({"publication_number": pubs})
    return pd.concat(
        [frame, graph.parse_publication_numbers(frame["publication_number"])], axis=1)


def test_invention_label_merges_only_ordinary_utility_kinds():
    nodes = _nodes(["US-4683202-A", "US-4683202-B1", "US-4683202-C1",
                    "US-D815778-S", "US-815778-A", "US-PP815778-P2"])
    labels = list(graph.invention_label(nodes))
    assert labels[:3] == ["4683202"] * 3
    # The design and plant documents keep their own publication number, and the
    # utility grant sharing the digits collapses to a different label.
    assert labels[3] == "US-D815778-S"
    assert labels[4] == "815778"
    assert labels[5] == "US-PP815778-P2"
    assert len(set(labels)) == 4


def test_collapse_scores_takes_the_maximum():
    nodes = _nodes(["US-4683202-A", "US-4683202-B1", "US-3061192-A"])
    nodes["pagerank"] = [1.0, 3.0, 2.0]
    nodes["indegree"] = [10, 40, 20]
    out = graph.collapse_scores(nodes, ["pagerank", "indegree"])
    assert len(out) == 2
    assert out.loc["4683202", "pagerank"] == 3.0
    assert out.loc["4683202", "indegree"] == 40
    assert out.loc["3061192", "pagerank"] == 2.0
