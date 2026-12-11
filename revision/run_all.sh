#!/bin/bash
# Re-run every script of the revision in order; each writes its .json next to it (overwriting the stored copy;
# `git diff --stat` then shows which results changed, and `git checkout -- .` restores them).
#   ./run_all.sh                 everything except the Brownian-dynamics replicas (about 3 min)
#   ./run_all.sh --with-bd       also re-run the BD replicas used in the paper (hours; see bd_replicas.py)
#   ./run_all.sh --with-bd all   also the two unfinished replicas (changes Table V slightly)
set -e
cd "$(dirname "$0")"
FC=../figure_code; TB=../tables
run() { echo "=== $*"; python3 "$@"; }
run transient_counterexample.py
run structural_form_check.py
run solver_check_ucm.py $TB solver_check_ucm.json
run solver_check_giesekus.py $TB solver_check_giesekus.json
run spectral_breadth.py
run lm_breadth.py
run double_reptation.py
run ldpe_laun.py
run fig2_rates.py $FC fig2_rates.json
run zimm_more.py $FC/data/fig7.json zimm_more.json
if [ "$1" = "--with-bd" ]; then run bd_replicas.py $FC bd_replicas.json "${2:-as-published}"; fi
run bd_uncertainty.py bd_replicas.json $FC/data/fene_bd_records.json bd_uncertainty.json
echo "=== done."
