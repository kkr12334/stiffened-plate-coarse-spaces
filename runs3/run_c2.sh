#!/bin/bash
# C2 check run (predeclared in PLAN_C2_2026-11-26.txt). Two queues in parallel, started 45 s apart
# (simultaneous starts can trip the Application Control DLL check on this PC).
# Usage: bash run_c2.sh   (from this folder)
cd "$(dirname "$0")"
PY=python
OUT="$(cygpath -w "$PWD")"
job() {  # set kappa label kappa_value
  "$PY" ../tools/run_t3_win.py --nf 128 --nc 32 --geom w32 --kappa "$3" --mset "$1" --ells 2,3,4,5 \
    --lifting lift2 --out "$OUT\\H32_128_$1_$2.json" > "H32_128_$1_$2.log" 2>&1
  echo "exit=$? $(date -u +%H:%M:%S)" >> "H32_128_$1_$2.log"
}
( job M3 k1e6 1e6; job M3 k1 1 ) &
sleep 45
( job M1Q k1e6 1e6; job M1Q k1 1 ) &
wait
echo "C2 queue finished $(date -u +%H:%M:%S)"
