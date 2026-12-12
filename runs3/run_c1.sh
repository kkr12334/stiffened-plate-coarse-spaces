#!/bin/bash
# C1 decay diagnostic (predeclared in PLAN_C1_2026-11-26.txt), run one job at a time.
cd "$(dirname "$0")"
PY=python
OUT="$(cygpath -w "$PWD")"
job() {  # set kappa_label kappa
  "$PY" ../tools/decay_diag.py --nf 128 --nc 16 --kappa "$3" --mset "$1" --out "$OUT\\DECAY_$1_$2.json" > "DECAY_$1_$2.log" 2>&1
  echo "exit=$? $(date +%H:%M:%S)" >> "DECAY_$1_$2.log"
}
job M3 k1e4 1e4
job M3 k1 1
job M3 k1e6 1e6
job M1Q k1e4 1e4
echo "C1 finished $(date +%H:%M:%S)"
