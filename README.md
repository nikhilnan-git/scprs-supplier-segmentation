# Validated behavioral segmentation of public-sector suppliers

Reproducibility package for the manuscript *Beyond Spend Ranking: Validated Behavioral Segmentation of Public-Sector Suppliers for Procurement Operational Excellence* (under review). Licensed under MIT; the SCPRS data are published by the California Department of General Services with no restrictions on public use.

This package reproduces every number, table, and figure in the manuscript from the public SCPRS purchase order data.

## Data

Download the SCPRS purchase order extract for fiscal years 2012-13 to 2014-15 from the California Open Data Portal (https://data.ca.gov/dataset/purchase-order-data). Put the data in a folder called `data/` (or the folder named by the environment variable `SCPRS_DATA_DIR`). The scripts accept either the single CSV currently served by the portal (`purchase-order-data-2012-2015-.csv`, about 157 MB) or the seven files `SCPRS_part_1.csv` to `SCPRS_part_7.csv` used for the reported results. The raw data are not included in this repository.

## Requirements

Python 3.10 with NumPy, pandas, and Matplotlib (exact versions in `requirements.txt`). All clustering algorithms and metrics are implemented from scratch in NumPy; SciPy and scikit-learn are not used.

## Running

```
pip install -r requirements.txt
SCPRS_DATA_DIR=/path/to/csvs bash run_all.sh
```

A full run takes roughly 15 to 25 minutes on a laptop. Random seeds are fixed (2024 for algorithms and resampling, 7 for permutation nulls, 99 for gap-statistic reference data), so results are identical across runs on the same library versions.

## What each file does

| File | Purpose | Manuscript location |
|---|---|---|
| `SCPRS_Replication.ipynb` | Original analysis notebook (four-segment specification, six algorithms) | Table 3 (K = 4 rows), Appendix C |
| `replication_run.py` | The notebook's code cells, run as a script; only the data and output paths differ | Same as above |
| `nb_algorithms.py` | Verbatim copy of the notebook's algorithm cells (13 and 14), imported by the validation scripts | Used by `v05`, `v10` |
| `pipeline.py` | The notebook's cleaning, feature, K-Means, and metric code wrapped as functions, plus tie-corrected Kruskal-Wallis and chi-square p-values | Used by all scripts below |
| `v01_kmeans_landscape.py` | K = 4 solution across 40 seeds | Section 4.1 |
| `v02_alt_solution.py` | Rival K = 4 partition | Section 4.1 |
| `v03_profiles.py` | Data inventory, procurement-route decomposition, hold-out variables, ABC classes, tie-corrected tests (K = 4) | Sections 3.1, 3.2, 4.6; Appendix B, C |
| `v04_structure.py` | K sweep (K = 1 to 9), permutation null, gap statistic, cluster-wise Jaccard (K = 4), VIF | Table 2, Fig. 2 |
| `v06_k6.py` | K = 6 solution landscape, cluster-wise Jaccard, supplier consistency, profiles | Section 4.3, 4.4; Table 4 |
| `v05_validity.py` | Algorithm comparison at K = 6, out-of-time test, migration, threshold and definition sensitivity | Tables 3, 7, 8 |
| `v07_followup.py` | Out-of-time baselines and bootstrap intervals, feature reduction at K = 6, segment tables, hold-out tests (K = 6) | Tables 4, 5, 6 |
| `v08_ablation_null.py` | Null-adjusted single-feature ablation at K = 4 and K = 6 | Section 4.8 |
| `v10_k4_harmonized.py` | K = 4 stability under the per-algorithm resampling protocol | Table 3 |
| `v11_noise_k6.py` | Noise injection at K = 6 | Section 4.4, Table 8 |
| `qc_manuscript_v2.py` | Manuscript checks (citations, phrasing, anonymization, number traceability) | Not part of the analysis |
| `v13_audit_followups.py` | Cleaning-stage counts, K = 6 landscape, matched single-variable out-of-time baselines, record-based route shares, audit of the largest records | Sections 3.1, 4.4, 4.6, 4.7; Table 6 |
| `v09_figures_values.py` | All figures and `paper_values_v2.json` (every reported number) | Figs. 1 to 6 |
| `v12_table_strings.py` | Formats every table cell from the values file | Tables 2 to 8, Appendix B, C |

## Checking the manuscript

`qc_manuscript_v2.py Manuscript_Anonymized.docx paper_values_v2.json` (requires pandoc) checks that every reference is cited and every citation has a reference, that no banned or outdated phrase appears, that the manuscript is anonymized, the abstract length, the order of figure and table citations, and that every number in the text traces to the values file.

## Notes

* The original notebook's logic is unchanged. All additional analyses are separate scripts that read its saved state and never modify the original variables.
* The notebook draws resampling subsets for all algorithms from one shared random stream, which gives a K = 4 K-Means stability of 0.637. The manuscript uses a per-algorithm stream (same subsets for every algorithm), which gives 0.608. Both values are reported in Appendix C.
* The variable names `invoice_count` and `median_invoice_value` are kept from the original code; each SCPRS record is a purchase order, and the manuscript calls these features order count and median order value.

* `paper_values_v2.json` and `tables_text.json` are the outputs of the full run, committed so readers can check reported numbers without rerunning. They are regenerated by `run_all.sh`.
