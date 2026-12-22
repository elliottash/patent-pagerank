#!/usr/bin/env python3
"""Stage 00: pull the three inputs from Google Patents Public Data (BigQuery).

    data/citations_cat.parquet   every citation listed by a US publication:
                                 citing_publication_number, cited_publication_number,
                                 category (DOCDB origin: APP, SEA, ...)
    data/patent_meta.parquet     every US publication: filing_year, grant_year,
                                 grant_date, cpc_code (first, then inventive, then
                                 lexicographic); stage 03 derives section and group
    data/us_grant_titles.parquet English titles of US utility grants (site only)

Needs Google Cloud credentials (``gcloud auth application-default login``), a
billing project (``--project`` or ``BQ_PROJECT``) and, for the citation table,
a dataset in that project to hold the query result (``--dataset``), because
the result is larger than BigQuery's limit for anonymous results. The three
queries scan about 60 GB. ``--dry-run`` prints the bytes each query would scan
without running it.

The public table changes as Google adds publications, so a fresh pull has more
rows than the paper's build (353,362,974 citation rows; see config.py).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

PUB = "`patents-public-data.patents.publications`"

SQL = {
    "citations": f"""
SELECT p.publication_number AS citing_publication_number,
       c.publication_number AS cited_publication_number,
       c.category           AS category
FROM {PUB} AS p, UNNEST(p.citation) AS c
WHERE p.country_code = 'US'
  AND c.publication_number IS NOT NULL AND c.publication_number != ''""",
    "meta": f"""
SELECT p.publication_number,
  CASE WHEN p.filing_date > 0 THEN CAST(FLOOR(p.filing_date / 10000) AS INT64) END AS filing_year,
  CASE WHEN p.grant_date  > 0 THEN CAST(FLOOR(p.grant_date  / 10000) AS INT64) END AS grant_year,
  p.grant_date AS grant_date,
  (SELECT c.code FROM UNNEST(p.cpc) AS c
     ORDER BY c.first DESC, c.inventive DESC, c.code LIMIT 1) AS cpc_code
FROM {PUB} AS p
WHERE p.country_code = 'US'""",
    "titles": f"""
SELECT publication_number,
  (SELECT t.text FROM UNNEST(title_localized) t WHERE t.language = 'en' LIMIT 1) AS title
FROM {PUB}
WHERE country_code = 'US' AND kind_code IN ('A', 'B1', 'B2')""",
}
OUT = {"citations": config.CITATIONS_CAT, "meta": config.PATENT_META,
       "titles": config.TITLES}


def run(client, name: str, dataset: str | None, dry: bool) -> None:
    from google.cloud import bigquery

    if dry:
        job = client.query(SQL[name], job_config=bigquery.QueryJobConfig(
            dry_run=True, use_query_cache=False))
        print(f"{name}: would scan {job.total_bytes_processed / 1e9:.1f} GB")
        return
    cfg = bigquery.QueryJobConfig()
    if name == "citations":
        if not dataset:
            raise SystemExit("--dataset is required for the citation table")
        cfg.destination = f"{client.project}.{dataset}.patent_pagerank_citations"
        cfg.write_disposition = "WRITE_TRUNCATE"
    job = client.query(SQL[name], job_config=cfg)
    job.result()
    print(f"{name}: scanned {job.total_bytes_processed / 1e9:.1f} GB", flush=True)
    rows = client.list_rows(job.destination)
    out = OUT[name]
    out.parent.mkdir(parents=True, exist_ok=True)
    writer, n = None, 0
    for batch in rows.to_arrow_iterable():
        tbl = pa.Table.from_batches([batch])
        if writer is None:
            writer = pq.ParquetWriter(out, tbl.schema, compression="zstd")
        writer.write_table(tbl)
        n += tbl.num_rows
    if writer is not None:
        writer.close()
    print(f"  wrote {out} ({n:,} rows)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", default=config.BQ_PROJECT)
    ap.add_argument("--dataset", help="BigQuery dataset for the citation result")
    ap.add_argument("--only", choices=list(SQL), action="append")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if not a.project:
        raise SystemExit("set --project or BQ_PROJECT")
    from google.cloud import bigquery
    client = bigquery.Client(project=a.project)
    for name in a.only or list(SQL):
        run(client, name, a.dataset, a.dry_run)


if __name__ == "__main__":
    main()
