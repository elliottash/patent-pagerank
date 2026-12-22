#!/usr/bin/env python3
"""age_adjust.py - the paper's four age adjustments and the Mariani rescaling.

What this module computes
-------------------------
Filing-year cohort adjustments, reproducing ``scripts/17_age_adjusted_pagerank.py``
term for term (cohorts with fewer than MIN_COHORT = 20 members get NaN, as do
rows with no filing year):

    pr_rescaled_mean      = pagerank / mean(pagerank | filing_year)
    pr_lz_score           = (ln pagerank - mean(ln pagerank | filing_year))
                            / sd(ln pagerank | filing_year)          [ddof = 1]
    pr_cohort_pct         = average-rank percentile of pagerank within filing_year
    pr_rescaled_mean_tech = pagerank / mean(pagerank | filing_year, cpc_section)
                            over CPC sections A-H only

``pr_rescaled_mean`` is the paper's "age-adjusted" r-tilde, ``pr_lz_score`` is
the "age-adj." regressor of Table 3, and ``pr_rescaled_mean_tech`` is the
"age-and-technology-adjusted" variant.

Mariani, Medo and Lafond (2019) rolling-window rescaling, reproducing
``scripts/23_mariani_rescaling.py`` and then adding the estimability guard the
audit introduced:

    R(p) = (p - mean(p | window)) / sd(p | window)
    R(c) = (c - mean(c | window)) / sd(c | window)

on index-clamped windows of DELTA = 15,000 US utility grants ordered by grant
date, over utility grants with a valid grant date only. A window is estimable
when at least N_MIN_CITED = 1,000 of its 15,000 members have at least one
forward citation AND its raw-PageRank coefficient of variation is at least
CV_MIN = 0.10. Rows whose window fails get R_p = NaN and R_p_estimable = False.
Without the guard a single 2026 forward citation becomes a 105-sigma outlier
(US-12552340-B2), a false positive the guard removes.

Paper exhibits served: Table 3 (pr_lz_score), Tables A.5, A.6,
A.7 and Figure A.10 (R_p, R_c), and every exhibit that rescales by cohort.

Functions take and return pandas DataFrames.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.metadata import connect  # noqa: F401,E402

MIN_COHORT = 20          # scripts/17: minimum cohort size for stable statistics
CPC_SECTIONS = tuple("ABCDEFGH")

DELTA = 15_000           # Mariani rolling-window width
N_MIN_CITED = 1_000      # estimability floor (a): window members with c >= 1
CV_MIN = 0.10            # estimability floor (b): window sd/mean of raw PageRank


# ------------------------------------------------------- cohort adjustments

def grouped_percentile(values: np.ndarray, group: np.ndarray,
                       valid: np.ndarray) -> np.ndarray:
    """Within-group average-rank percentile, 0-100, NaN where ``valid`` is False.

    This is ``groupby(group)[values].rank(pct=True) * 100`` written with numpy,
    which is what scripts/17 computes cohort by cohort. Ties share the mean of
    the ranks they span.
    """
    out = np.full(values.size, np.nan)
    v = values[valid]
    g = group[valid]
    n = v.size
    if n == 0:
        return out
    order = np.lexsort((v, g))
    gs = g[order]
    vs = v[order]
    gstart = np.flatnonzero(np.concatenate(([True], gs[1:] != gs[:-1])))
    gend = np.concatenate((gstart[1:], [n]))
    gsize = gend - gstart
    pos = np.arange(n) - np.repeat(gstart, gsize)          # 0-based within group
    newrun = np.concatenate(([True], (vs[1:] != vs[:-1]) | (gs[1:] != gs[:-1])))
    rstart = np.flatnonzero(newrun)
    rend = np.concatenate((rstart[1:], [n]))
    runlen = rend - rstart
    avgpos = pos[rstart] + (runlen + 1) / 2.0              # 1-based average rank
    del gstart, gend, newrun, rstart, rend, vs, gs
    ranks = np.repeat(avgpos, runlen)
    del avgpos, runlen, pos
    pct = ranks / np.repeat(gsize, gsize) * 100.0
    del ranks, gsize
    res = np.empty(n, dtype="float64")
    res[order] = pct
    out[valid] = res
    return out


def cohort_rescale(df: pd.DataFrame, year_col: str = "filing_year",
                   min_cohort: int = MIN_COHORT, copy: bool = True) -> pd.DataFrame:
    """Add pr_rescaled_mean, pr_lz_score and pr_cohort_pct.

    ``df`` needs ``pagerank`` and ``year_col``. Rows with a missing year, or in
    a cohort smaller than ``min_cohort``, get NaN in all three columns, exactly
    as scripts/17 leaves them. ``copy=False`` adds the columns to ``df``
    itself, which the 12M-row pipeline uses to stay inside its memory budget.
    """
    out = df.copy() if copy else df
    year = pd.to_numeric(out[year_col], errors="coerce").to_numpy(dtype="float64")
    pr = pd.to_numeric(out["pagerank"], errors="coerce").to_numpy(dtype="float64")
    log_pr = np.log(np.clip(pr, 1e-20, None))

    valid = ~np.isnan(year)
    keys = np.unique(year[valid])
    idx = np.searchsorted(keys, year[valid])
    count = np.bincount(idx, minlength=keys.size)
    pr_sum = np.bincount(idx, weights=pr[valid], minlength=keys.size)
    lp = log_pr[valid]
    lp_sum = np.bincount(idx, weights=lp, minlength=keys.size)
    lp_mean = np.divide(lp_sum, count, out=np.full(keys.size, np.nan),
                        where=count > 0)
    resid = lp - lp_mean[idx]
    lp_ss = np.bincount(idx, weights=resid * resid, minlength=keys.size)
    with np.errstate(invalid="ignore", divide="ignore"):
        lp_std = np.sqrt(lp_ss / (count - 1))              # ddof = 1, as pandas .std()
        pr_mean = pr_sum / count
    del resid, lp_ss, lp_sum, lp

    big = count >= min_cohort
    full_idx = np.zeros(year.size, dtype="int64")
    full_idx[valid] = idx
    has_stats = valid.copy()
    has_stats[valid] = big[idx]

    with np.errstate(invalid="ignore", divide="ignore"):
        out["pr_rescaled_mean"] = np.where(has_stats, pr / pr_mean[full_idx], np.nan)
        std_safe = np.where(np.isfinite(lp_std), lp_std, 1.0)
        std_safe = np.clip(std_safe, 1e-20, None)
        mean_safe = np.where(np.isfinite(lp_mean), lp_mean, 0.0)
        out["pr_lz_score"] = np.where(
            has_stats, (log_pr - mean_safe[full_idx]) / std_safe[full_idx], np.nan)

    del log_pr, std_safe, mean_safe, valid, idx
    out["pr_cohort_pct"] = grouped_percentile(pr, full_idx, has_stats)
    return out


def cell_rescale(df: pd.DataFrame, year_col: str = "filing_year",
                 section_col: str = "cpc_section",
                 min_cell: int = MIN_COHORT, copy: bool = True) -> pd.DataFrame:
    """Add pr_rescaled_mean_tech: filing-year x CPC-section cell mean rescaling.

    Only CPC sections A-H count as a cell; every other section value, and every
    missing year, gets NaN. Cells with fewer than ``min_cell`` members get NaN.
    ``copy=False`` adds the column to ``df`` itself.
    """
    out = df.copy() if copy else df
    year = pd.to_numeric(out[year_col], errors="coerce").to_numpy(dtype="float64")
    pr = pd.to_numeric(out["pagerank"], errors="coerce").to_numpy(dtype="float64")
    sec = out[section_col].astype("string")
    sec_idx = np.full(year.size, -1, dtype="int64")
    for j, letter in enumerate(CPC_SECTIONS):
        sec_idx[(sec == letter).fillna(False).to_numpy()] = j
    del sec

    valid = (~np.isnan(year)) & (sec_idx >= 0)
    keys = np.unique(year[valid]) if valid.any() else np.array([], dtype="float64")
    n_sec = len(CPC_SECTIONS)
    cell = np.zeros(year.size, dtype="int64")
    if keys.size:
        yi = np.searchsorted(keys, year[valid])
        cell[valid] = yi * n_sec + sec_idx[valid]
    size = keys.size * n_sec
    count = np.bincount(cell[valid], minlength=size)
    total = np.bincount(cell[valid], weights=pr[valid], minlength=size)
    with np.errstate(invalid="ignore", divide="ignore"):
        cell_mean = np.where(count >= min_cell, total / np.maximum(count, 1), np.nan)
    has_cell = valid.copy()
    if size:
        has_cell[valid] = count[cell[valid]] >= min_cell
    else:
        has_cell[:] = False
    with np.errstate(invalid="ignore", divide="ignore"):
        out["pr_rescaled_mean_tech"] = np.where(
            has_cell, pr / cell_mean[cell] if size else np.nan, np.nan)
    return out


# ------------------------------------------------------- Mariani rescaling

def window_bounds(n: int, delta: int = DELTA) -> tuple[np.ndarray, np.ndarray]:
    """Index-clamped fixed-width windows, as scripts/23 builds them."""
    half = delta // 2
    i = np.arange(n)
    lo = np.clip(i - half, 0, max(n - delta, 0))
    return lo, lo + min(delta, n)


def window_mean_sd(x: np.ndarray, lo: np.ndarray, hi: np.ndarray,
                   delta: int = DELTA) -> tuple[np.ndarray, np.ndarray]:
    """Raw-scale window mean and sd, computed exactly as scripts/23 does.

    scripts/23 affinely standardises the series before the cumulative sums so
    the 1e-8 PageRank magnitudes stay well conditioned; the z-score is
    invariant to that transform. The same arithmetic is reproduced here and the
    window moments are mapped back to the raw scale, so the unguarded output is
    bit-comparable with the stored artifact.
    """
    delta = min(delta, x.size)
    g_mean = float(x.mean())
    g_std = float(x.std(ddof=1))
    if not np.isfinite(g_std) or g_std == 0.0:
        g_std = 1.0
    xs = (x - g_mean) / g_std
    cs = np.concatenate(([0.0], np.cumsum(xs)))
    cs2 = np.concatenate(([0.0], np.cumsum(xs * xs)))
    mean = (cs[hi] - cs[lo]) / delta
    mean2 = (cs2[hi] - cs2[lo]) / delta
    if delta > 1:
        var = (mean2 - mean * mean) * delta / (delta - 1)
    else:
        var = np.zeros_like(mean)
    sd = np.sqrt(np.clip(var, 0.0, None))
    return g_mean + mean * g_std, sd * g_std


def _zscore(x: np.ndarray, mean_raw: np.ndarray, sd_raw: np.ndarray,
            ok: np.ndarray) -> np.ndarray:
    out = np.full(x.size, np.nan)
    out[ok] = (x[ok] - mean_raw[ok]) / sd_raw[ok]
    return out


MARIANI_COLUMNS = ["publication_number", "pagerank", "indegree", "grant_date"]


def mariani_universe(df: pd.DataFrame) -> pd.DataFrame:
    r"""US grants with a valid grant date, ordered as scripts/23 orders them.

    The predicate is scripts/23's, character for character: the publication
    number starts with ``US-``, does not match ``^US-20\d{7,}-`` (an
    application), does not match ``^US-(D|PP|RE|H|T)\d`` (design, plant,
    reissue, statutory invention registration, defensive publication), and the
    grant date is present and positive. On the V2 node set that is 11,097,978
    rows, which is the row count of the repository's stored
    ``pagerank_rescaled_mariani.parquet``.

    Note that the predicate is an exclusion list, not the ordinary-utility test
    ``^US-\d``, so it keeps two documents that are not ordinary utility grants:
    ``US-AI120-I3`` (an 1855 additional improvement) and ``US-X1-I1`` (the 1790
    X-series patent). They are the oldest two rows of the ordering and they are
    kept here so R(p) reproduces the stored artifact exactly.

    Rows are sorted by grant date and then by the numeric patent number with a
    stable sort, and the caller's index is preserved so results can be written
    back by label instead of through a 12M-row string join.
    """
    need = [c for c in MARIANI_COLUMNS if c in df.columns]
    d = df[need]
    pub = d["publication_number"].astype("string")
    gd = pd.to_numeric(d["grant_date"], errors="coerce")
    keep = (pub.str.startswith("US-").fillna(False).to_numpy()
            & ~pub.str.match(r"^US-20\d{7,}-").fillna(False).to_numpy()
            & ~pub.str.match(r"^US-(?:D|PP|RE|H|T)\d").fillna(False).to_numpy()
            & gd.notna().to_numpy() & (gd.fillna(0).to_numpy() > 0))
    d = d[keep].copy()
    d["_num"] = pd.to_numeric(
        d["publication_number"].astype("string")
        .str.extract(r"^US-(?:D|PP)?(\d+)-", expand=False), errors="coerce")
    d["_gd"] = pd.to_numeric(d["grant_date"], errors="coerce")
    d = d.sort_values(["_gd", "_num"], kind="mergesort")
    return d.drop(columns=["_num", "_gd"])


def mariani_rescale(df: pd.DataFrame, delta: int = DELTA,
                    n_min_cited: int = N_MIN_CITED,
                    cv_min: float = CV_MIN,
                    guard: bool = True,
                    keep_unguarded: bool = True) -> pd.DataFrame:
    """R_p, R_c and R_p_estimable on an already-ordered utility-grant frame.

    ``df`` must be the output of ``mariani_universe`` (or a fixture in the same
    order) and carry ``pagerank`` and ``indegree``. The returned frame adds

      R_p, R_c           guarded z-scores (NaN where the window is not estimable)
      R_p_unguarded      the z-score scripts/23 produces, for before/after work
      R_p_estimable      False exactly where the guard or sd > 0 fails
      R_c_estimable      the same test for R(c), window cited-member test only
      win_n_cited        window members with at least one forward citation
      win_cv_pagerank    window sd/mean of raw PageRank

    With ``guard=False`` the guard is switched off and R_p equals
    R_p_unguarded, which is what reproduces the stored artifact.
    """
    out = df.copy()
    n = len(out)
    lo, hi = window_bounds(n, delta)
    eff = min(delta, n)
    pr = pd.to_numeric(out["pagerank"], errors="coerce").to_numpy(dtype=np.float64)
    ind = pd.to_numeric(out["indegree"], errors="coerce").to_numpy(dtype=np.float64)

    cited_cs = np.concatenate(([0.0], np.cumsum((ind > 0).astype(np.float64))))
    n_cited = (cited_cs[hi] - cited_cs[lo]).astype(np.int64)
    del cited_cs

    mean_p, sd_p = window_mean_sd(pr, lo, hi, eff)
    mean_c, sd_c = window_mean_sd(ind, lo, hi, eff)
    with np.errstate(divide="ignore", invalid="ignore"):
        cv_p = np.where(mean_p > 0, sd_p / mean_p, 0.0)

    ok_p = sd_p > 0
    ok_c = sd_c > 0
    if guard:
        ok_p_guard = ok_p & (n_cited >= n_min_cited) & (cv_p >= cv_min)
        ok_c_guard = ok_c & (n_cited >= n_min_cited)
    else:
        ok_p_guard, ok_c_guard = ok_p, ok_c

    if keep_unguarded:
        out["R_p_unguarded"] = _zscore(pr, mean_p, sd_p, ok_p)
    out["R_p"] = _zscore(pr, mean_p, sd_p, ok_p_guard)
    out["R_c"] = _zscore(ind, mean_c, sd_c, ok_c_guard)
    del mean_c, sd_c, mean_p, sd_p, pr, ind, lo, hi
    out["R_p_estimable"] = ok_p_guard
    out["R_c_estimable"] = ok_c_guard
    out["win_n_cited"] = n_cited
    out["win_cv_pagerank"] = cv_p
    return out


def add_mariani(df: pd.DataFrame, copy: bool = True, **kw) -> pd.DataFrame:
    """Attach R_p, R_c and R_p_estimable to a full node frame.

    Rows outside the Mariani universe (non-utility documents, grants with no
    grant date) keep R_p = R_c = NaN and R_p_estimable = False, so a descending
    sort can never put an unestimable row at the top.
    """
    kw.setdefault("keep_unguarded", False)
    uni = mariani_rescale(mariani_universe(df), **kw)
    out = df.copy() if copy else df
    for col in ("R_p", "R_c"):
        out[col] = np.nan
        out.loc[uni.index, col] = uni[col].to_numpy()
    for col in ("R_p_estimable", "R_c_estimable"):
        out[col] = False
        out.loc[uni.index, col] = uni[col].to_numpy()
        out[col] = out[col].astype(bool)
    out["in_mariani_universe"] = False
    out.loc[uni.index, "in_mariani_universe"] = True
    return out


# ---------------------------------------------------- network premium (A.21)

def network_premium(df: pd.DataFrame,
                    pagerank_col: str = "pagerank",
                    citation_col: str = "indegree",
                    year_col: str = "filing_year") -> tuple[pd.DataFrame, dict]:
    """The PageRank network premium of Figures A.19 and A.20.

    Reproduces `the original research script 19_network_premium.py` lines 100-127 with one
    display change: the logs are base 10, per the package's plotting
    convention. Rows missing the PageRank, the citation count or the filing
    year are dropped. Both log10(PageRank) and log10(max(citations, 1)) are
    demeaned within filing-year cohorts, the demeaned log PageRank is regressed
    on the demeaned log citations with no intercept, and the residual is the
    premium: a positive value means a patent carries more PageRank than its
    citation count and its vintage predict.

    The slope and the R-squared do not depend on the log base; the residual's
    scale does, so the statistics carry the standard deviation in both units.

    Returns ``(frame, stats)``. ``frame`` is the input rows that survived, with
    ``l_pr``, ``l_cit``, their demeaned versions and ``premium`` added.
    ``stats`` carries N, slope, within_r2, total_r2, sd_log10 and sd_ln.
    """
    ln10 = float(np.log(10.0))
    out = df.dropna(subset=[pagerank_col, citation_col, year_col])
    out[year_col] = out[year_col].astype(int)
    out["l_pr"] = np.log10(np.clip(out[pagerank_col].to_numpy(dtype="float64"),
                                   1e-15, None))
    out["l_cit"] = np.log10(np.clip(out[citation_col].to_numpy(dtype="float64"),
                                    1, None))
    for c in ("l_pr", "l_cit"):
        out[c + "_dm"] = out[c] - out.groupby(year_col)[c].transform("mean")

    x = out["l_cit_dm"].to_numpy()
    y = out["l_pr_dm"].to_numpy()
    slope = float((x * y).sum() / (x * x).sum())
    resid = y - slope * x
    out["premium"] = resid
    out = out.drop(columns=["l_pr_dm", "l_cit_dm"])
    yy = out["l_pr"].to_numpy()
    stats = {
        "N": int(len(out)),
        "slope": slope,
        "within_r2": 1.0 - float((resid ** 2).sum()) / float((y ** 2).sum()),
        "total_r2": 1.0 - float((resid ** 2).sum())
                    / float(((yy - yy.mean()) ** 2).sum()),
        "sd_log10": float(resid.std(ddof=1)),
    }
    stats["sd_ln"] = stats["sd_log10"] * ln10
    return out, stats


# ---------------------------------------------- Tables A.6 and A.7 selection

def mariani_eligible(df: pd.DataFrame) -> pd.DataFrame:
    """Rows a top-R(p) table may display: grants whose R(p) is estimable.

    the original research script 25_mariani_top_patent_tables.py and `:297` take a bare
    `nlargest` on the unguarded score, so a grant from the newest cohorts with a
    single forward citation can reach the top. Here the estimability guard of
    `mariani_rescale` alone decides: a row whose reference window is not
    estimable carries R_p = NaN and R_p_estimable = False and is dropped before
    any ranking, so no unestimable row can reach the top of a descending sort.
    No other condition is applied.
    """
    d = df[df["R_p"].notna()]
    if "R_p_estimable" in d.columns:
        d = d[d["R_p_estimable"].fillna(False).astype(bool)]
    return d.copy()


def mariani_top(df: pd.DataFrame, n: int = 15) -> pd.DataFrame:
    """Table A.6: the `n` highest R(p) grants with an estimable reference window."""
    top = mariani_eligible(df).nlargest(n, "R_p").reset_index(drop=True)
    top.insert(0, "rank", range(1, len(top) + 1))
    return top


def mariani_by_decade(df: pd.DataFrame, n_per_decade: int = 2,
                      lo_decade: int = 1900, hi_decade: int = 2020) -> pd.DataFrame:
    """Table A.7: the top `n_per_decade` grants of each grant decade by R(p).

    Every decade is ranked on the same eligible rows (`mariani_eligible`), so
    the guard, not a hand edit of one decade, keeps unestimable rows out.
    """
    d = mariani_eligible(df)
    d = d[d["grant_year"].notna()].copy()
    d["decade"] = (d["grant_year"] // 10 * 10).astype("int64")
    d = d[(d["decade"] >= lo_decade) & (d["decade"] <= hi_decade)]
    pieces = []
    for dec, grp in d.groupby("decade", sort=True):
        t = grp.nlargest(n_per_decade, "R_p").reset_index(drop=True)
        t.insert(0, "rank", range(1, len(t) + 1))
        t["decade"] = int(dec)
        pieces.append(t)
    return pd.concat(pieces, ignore_index=True)
