#!/bin/bash
# 11 Dec 2026: the Table 22 (tails of the cy function of cell (8,8)) entries that had no archived record,
# plus the full-basis tails they come with (Table 11). Same script and options as runs3/run_c1.sh:
# tools/decay_diag.py --nf 128 --nc 16. Two runs at a time (about 4 GB of free memory on this PC).
cd "$(dirname "$0")/.."
PY=${PY:-python}  # <local> virtual environment
run() { m=$1; k=$2; n=$3; "$PY" tools/decay_diag.py --nf 128 --nc 16 --kappa $k --mset $m --out runs4/DECAY_${m}_k${n}.json > runs4/DECAY_${m}_k${n}.log 2>&1; echo "done $m $n rc=$?"; }
export -f run; export PY
printf '%s\n' "M3 1e2 1e2" "M1Q 1e2 1e2" "M1 1 1" "M1 1e2 1e2" "M1 1e4 1e4" "M1 1e6 1e6" "M2 1 1" "M2 1e2 1e2" "M2 1e4 1e4" "M2 1e6 1e6" | xargs -P 2 -L 1 bash -c 'run $0 $1 $2'
echo ALL DONE
