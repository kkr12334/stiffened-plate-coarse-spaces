#!/bin/bash
# 11 Dec 2026, after run_decay_t22.sh: (1) M1Q decay at kappa = 1 and 1e6 in this working copy (they were first run
# on 11 Dec in 02_working/review_2026-12-11_test_runs with byte-identical solver code apart from line endings);
# (2) Table 14 lifting norms (tools/archive_dev_values.py liftnorm), one job at a time, alongside
# (3) Table 19 middle column (tools/archive_dev_values.py oldlift). At most two jobs at a time (memory).
cd "$(dirname "$0")/.."
PY=${PY:-python}  # <local> virtual environment
for c in "1 1" "1e6 1e6"; do set -- $c
  OMP_NUM_THREADS=1 "$PY" tools/decay_diag.py --nf 128 --nc 16 --kappa $1 --mset M1Q --out runs4/DECAY_M1Q_k$2.json > runs4/DECAY_M1Q_k$2.log 2>&1 &
done; wait; echo "decay M1Q done"
(
for c in "16 M3" "8 M3" "32 M3" "16 M1" "8 M1" "32 M1" "16 M1Q" "16 M2"; do set -- $c
  "$PY" tools/archive_dev_values.py liftnorm $1 $2 runs4/LIFTNORM_$1_$2.json > runs4/LIFTNORM_$1_$2.log 2>&1; echo "liftnorm $1 $2 rc=$?"
done
) &
"$PY" tools/archive_dev_values.py oldlift runs4/OLDLIFT_M3_k1e4.json > runs4/OLDLIFT_M3_k1e4.log 2>&1; echo "oldlift rc=$?"
wait; echo ALL DONE
