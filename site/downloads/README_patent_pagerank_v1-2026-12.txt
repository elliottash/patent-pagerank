Patent PageRank scores, version v1-2026-12
https://elliottash.com/patents/

Abrams, David S., and Elliott Ash. "Searching for Innovation: Understanding Patent
Impact with Google's PageRank Algorithm." Working paper, 2026.

One row per US utility patent granted 1947-2025 that the paper analyzes (9,347,886 patents).
Most 2025 grants and all 2026 grants are excluded because they have had little time to be cited.

Graph: every citation from a US granted patent to another US granted patent in Google Patents
Public Data (extracted June 2026): about 12.0 million patents and 160 million citations.
PageRank: damping factor 0.85, dangling mass spread uniformly, convergence 1e-6 (L1).

Columns
  publication_number   Google Patents publication number, e.g. US-6285999-B1
  title                English title from Google Patents
  grant_date           grant date, YYYYMMDD
  filing_year          year the application was filed
  cpc_code             primary Cooperative Patent Classification code
  cpc_section          CPC section, A-H
  forward_citations    citations received from later US patents
  backward_citations   US patents this patent cites
  pagerank             raw PageRank; sums to one over all 12.0 million graph nodes
  R_p                  raw PageRank standardized within grant month: (score - month mean) / month SD
  R_c                  forward citations standardized within grant month the same way
  R_p_pct_month        percentile of R_p among patents granted the same month, 0-100;
                       tied patents share the average rank
  R_c_pct_month        same for R_c (all uncited patents in a month share one percentile)
  pr_age_adj           PageRank / mean PageRank of patents filed the same year (1 = average)
  pr_age_tech_adj      PageRank / mean PageRank of patents filed the same year in the same CPC section;
                       empty when the cell has fewer than 20 patents

Files
  patent_pagerank_scores_v1-2026-12.parquet / .csv.gz   all patents, all columns
  patent_pagerank_top10000_v1-2026-12.csv               top 10,000 by pr_age_tech_adj (the paper's preferred
                                                         measure for comparing across years and fields)

Notes
  The graph pools examiner-added and applicant-added citations. Patents granted before 1947, non-utility
  patents and grants after January 2025 stay in the graph (their citations pass scores along) but are not in
  the files.
  R_p is a z-score; it can reach higher values in months with more grants, so all-years rankings by R_p
  lean toward recent, high-volume years.

Sources and license
  Patent titles, dates, classifications and citations: Google Patents Public Data (CC BY 4.0).
  Scores: CC BY 4.0. Please cite the paper above.
