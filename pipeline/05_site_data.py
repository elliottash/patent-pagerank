#!/usr/bin/env python3
"""Stage 05: build the data behind https://elliottash.com/patents/.

Reads data/pipeline/scores.parquet (stage 04) and data/us_grant_titles.parquet
(stage 00) and writes
  site/data/shards/*.tsv   lookup files, one per 10,000 patent numbers
  site/data/tops/*.json    top lists by grant year, decade and all years
  site/data/charts.json    chart data;  site/data/meta.json  sizes and counts
  site/downloads/          full score files (Parquet, CSV) and the top 10,000

Percentiles are within grant month, the same comparison group as R(p) and R(c),
with ties averaged (paper Eq. 2): 100 * (patents with a lower score + half of
those with the same score) / patents that month.
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
import duckdb
PAT = config.PIPELINE/'scores.parquet'
TIT = config.TITLES
SITE = config.SITE; DATA = SITE/'data'; DL = SITE/'downloads'
VERSION = 'v1-2026-12'
for d in (DATA/'shards', DATA/'tops', DL): d.mkdir(parents=True, exist_ok=True)
c = duckdb.connect(); c.execute(f"SET threads={config.DUCKDB_THREADS}; SET memory_limit='{config.DUCKDB_MEMORY_LIMIT}'; SET temp_directory='{config.DUCKDB_TMP.as_posix()}'")
c.execute(f"""CREATE TABLE t AS
 WITH titles AS (SELECT publication_number, any_value(title) AS title FROM read_parquet('{TIT}') GROUP BY 1)
 SELECT p.publication_number, p.num, regexp_replace(coalesce(tt.title,''), '[\\t\\r\\n]+', ' ', 'g') AS title,
   p.grant_date, p.grant_year, p.filing_year, p.cpc_code, p.cpc_section,
   p.indegree AS forward_citations, p.outdegree AS backward_citations, p.pagerank,
   p.R_p, p.R_c,
   50*((rank() OVER wp - 1) + cume_dist() OVER wp * count(*) OVER (PARTITION BY p.grant_date//100)) / count(*) OVER (PARTITION BY p.grant_date//100) AS pct_p,
   50*((rank() OVER wc - 1) + cume_dist() OVER wc * count(*) OVER (PARTITION BY p.grant_date//100)) / count(*) OVER (PARTITION BY p.grant_date//100) AS pct_c,
   p.pr_rescaled_mean AS pr_age_adj, p.pr_rescaled_mean_tech AS pr_age_tech_adj
 FROM read_parquet('{PAT}') p LEFT JOIN titles tt USING (publication_number)

 WINDOW wp AS (PARTITION BY p.grant_date//100 ORDER BY p.R_p), wc AS (PARTITION BY p.grant_date//100 ORDER BY p.R_c)""")
n, nt = c.execute("SELECT count(*), count(*) FILTER (WHERE title<>'') FROM t").fetchone()
print('patents', n, 'with title', nt, flush=True)

# 1. bulk downloads
cols = """publication_number, title, grant_date, filing_year, cpc_code, cpc_section, forward_citations, backward_citations,
  pagerank, round(R_p,6) AS R_p, round(R_c,6) AS R_c, round(pct_p,3) AS R_p_pct_month, round(pct_c,3) AS R_c_pct_month,
  round(pr_age_adj,6) AS pr_age_adj, round(pr_age_tech_adj,6) AS pr_age_tech_adj"""
base = f'patent_pagerank_scores_{VERSION}'
c.execute(f"COPY (SELECT {cols} FROM t ORDER BY num) TO '{DL}/{base}.parquet' (FORMAT parquet, COMPRESSION zstd)")
c.execute(f"COPY (SELECT {cols} FROM t ORDER BY num) TO '{DL}/{base}.csv.gz' (HEADER, COMPRESSION gzip)")
c.execute(f"COPY (SELECT {cols} FROM t WHERE pr_age_tech_adj IS NOT NULL ORDER BY pr_age_tech_adj DESC LIMIT 10000) TO '{DL}/patent_pagerank_top10000_{VERSION}.csv' (HEADER)")
print('downloads done', flush=True)

# 2. lookup shards: one TSV per 10,000 patent numbers
c.execute("""CREATE TABLE s AS SELECT num//10000 AS shard, num, title, grant_date, filing_year, coalesce(cpc_code,'') cpc,
  forward_citations fc, backward_citations bc, round(R_p,3) rp, round(R_c,3) rc, round(pct_p,1) pp, round(pct_c,1) pc,
  round(pr_age_tech_adj,3) tech FROM t""")
shards = [r[0] for r in c.execute("SELECT DISTINCT shard FROM s ORDER BY 1").fetchall()]
for sh in shards:
    c.execute(f"COPY (SELECT num,title,grant_date,filing_year,cpc,fc,bc,rp,rc,pp,pc,tech FROM s WHERE shard={sh} ORDER BY num) TO '{DATA}/shards/{sh}.tsv' (HEADER false, DELIMITER '\t', QUOTE '')")
print('shards', len(shards), flush=True)

# 3. top lists by grant year, decade and all years; by CPC section and overall
c.execute("""CREATE TABLE g AS SELECT *, (pct_p - pct_c) AS div, grant_year//10*10 AS decade FROM t""")
MEAS = {'R_p': 'R_p', 'R_c': 'R_c', 'tech': 'pr_age_tech_adj', 'div': 'div'}
def tops(where, k):
    out = {}
    for m, col in MEAS.items():
        extra = " AND forward_citations>0" if m == 'div' else ""
        rows = c.execute(f"""SELECT coalesce(cpc_section,'?') sec, num, title, grant_date, cpc_code, forward_citations, round(R_p,2), round(R_c,2),
              round(pct_p,1), round(pct_c,1), round(pr_age_tech_adj,2), rk FROM (
             SELECT *, row_number() OVER (PARTITION BY cpc_section ORDER BY {col} DESC NULLS LAST, R_p DESC, num) rk FROM g WHERE {where}{extra} AND {col} IS NOT NULL)
             WHERE rk<={k} UNION ALL
             SELECT 'all', num, title, grant_date, cpc_code, forward_citations, round(R_p,2), round(R_c,2), round(pct_p,1), round(pct_c,1), round(pr_age_tech_adj,2), rk FROM (
             SELECT *, row_number() OVER (ORDER BY {col} DESC NULLS LAST, R_p DESC, num) rk FROM g WHERE {where}{extra} AND {col} IS NOT NULL) WHERE rk<={k}""").fetchall()
        d = {}
        for r in sorted(rows, key=lambda r: (r[11], r[1])): d.setdefault(r[0], []).append(list(r[1:11]))
        out[m] = d
    return out
def dump(name, obj): (DATA/'tops'/f'{name}.json').write_text(json.dumps(obj, separators=(',', ':')))
years = [r[0] for r in c.execute("SELECT DISTINCT grant_year FROM g ORDER BY 1").fetchall()]
for y in years: dump(str(y), tops(f"grant_year={y}", 50))
for dcd in sorted({y//10*10 for y in years}): dump(f"d{dcd}", tops(f"decade={dcd}", 100))
dump('all', tops("TRUE", 100))
print('tops done', flush=True)

# 4. chart data: heatmap of month percentiles (50x50), yearly series by section
heat = {}
for sec, cnt in c.execute("""SELECT coalesce(cpc_section,'?'), list(struct_pack(x:=bx, y:=bpr, n:=n) ORDER BY bx, bpr) FROM (
      SELECT cpc_section, least(49, floor(pct_c/2))::INT bx, least(49, floor(pct_p/2))::INT bpr, count(*) n FROM g GROUP BY ALL) GROUP BY 1 ORDER BY 1""").fetchall():
    heat[sec] = [[r['x'], r['y'], r['n']] for r in cnt]
heat['all'] = [list(r) for r in c.execute("SELECT least(49, floor(pct_c/2))::INT, least(49, floor(pct_p/2))::INT, count(*) FROM g GROUP BY ALL ORDER BY 1, 2").fetchall()]
series = [list(r) for r in c.execute("""SELECT grant_year, coalesce(cpc_section,'?'), count(*), round(avg(forward_citations),2), round(avg(pct_p-pct_c),2)
      FROM g GROUP BY ALL UNION ALL SELECT grant_year, 'all', count(*), round(avg(forward_citations),2), round(avg(pct_p-pct_c),2) FROM g GROUP BY ALL ORDER BY 1,2""").fetchall()]
meta = {'version': VERSION, 'n_patents': n, 'n_titles': nt, 'years': years, 'shards': [min(shards), max(shards)],
        'downloads': {f.name: f.stat().st_size for f in sorted(DL.iterdir()) if f.is_file()}}
(DATA/'charts.json').write_text(json.dumps({'heat': heat, 'series': series}, separators=(',', ':')))
(DATA/'meta.json').write_text(json.dumps(meta, indent=1))
print(json.dumps(meta, indent=1))
