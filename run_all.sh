#!/usr/bin/env bash
# Reproduces every number, table and figure in the revised manuscript.
# Usage: SCPRS_DATA_DIR=/path/to/csvs bash run_all.sh      (default data folder: ./data)
set -euo pipefail
mkdir -p repro
echo "[1/14] Original notebook (logic unchanged; data loading and paths only)"; python3 replication_run.py > repro/run_log.txt
echo "[2/14] K=4 solution landscape";        python3 v01_kmeans_landscape.py > log_v01.txt
echo "[3/14] Rival K=4 solution";            python3 v02_alt_solution.py     > log_v02.txt
echo "[4/14] Profiles, routes, hold-outs";   python3 v03_profiles.py         > log_v03.txt
echo "[5/14] K sweep, null, Jaccard";        python3 v04_structure.py        > log_v04.txt
echo "[6/14] K=6 deep-dive";                 python3 v06_k6.py               > log_v06.txt
echo "[7/14] Algorithms K=6, out-of-time, migration, sensitivity"; python3 v05_validity.py > log_v05.txt
echo "[8/14] Out-of-time baselines, feature reduction, K=6 tables"; python3 v07_followup.py > log_v07.txt
echo "[9/14] Audit follow-ups (matched baselines, route records, data audit)"; python3 v13_audit_followups.py > log_v13.txt
echo "[10/14] Null-adjusted ablation";        python3 v08_ablation_null.py    > log_v08.txt
echo "[11/14] Harmonized K=4 stability";     python3 v10_k4_harmonized.py    > log_v10.txt
echo "[12/14] Noise injection K=6";          python3 v11_noise_k6.py         > log_v11.txt
echo "[13/14] Figures and values file";      python3 v09_figures_values.py   > log_v09.txt
echo "[14/14] Table strings";                python3 v12_table_strings.py    > log_v12.txt
echo "Done. See paper_values_v2.json, tables/, fig/ and repro/."
