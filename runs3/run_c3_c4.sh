#!/bin/bash
# C3 (placement without splitting) and C4 (nu = 0.3), predeclared in PLAN_C3_C4_2026-11-30.txt.
# Three queues, started 45 s apart (simultaneous starts can trip the Application Control DLL check on this PC).
cd "$(dirname "$0")"
PY=python
OUT="$(cygpath -w "$PWD")"
c3() {  # set klabel kappa
  "$PY" ../tools/run_t3_win.py --nf 128 --nc 16 --geom w32top --kappa "$3" --mset "$1" --ells 2,3,4 \
    --lifting lift2 --out "$OUT\\P16top_$1_$2.json" > "P16top_$1_$2.log" 2>&1
  echo "exit=$? $(date +%H:%M:%S)" >> "P16top_$1_$2.log"
}
c4() {  # nu set klabel kappa ells tag
  PLATE_NU="$1" "$PY" ../tools/run_nu_static.py --nf 128 --nc 16 --geom w32 --kappa "$4" --mset "$2" --ells "$5" \
    --lifting lift2 --out "$OUT\\$6_$2_$3.json" > "$6_$2_$3.log" 2>&1
  echo "exit=$? $(date +%H:%M:%S)" >> "$6_$2_$3.log"
}
( c3 M3 k1e4 1e4; c3 M3 k1 1; c3 M3 k1e6 1e6 ) &
sleep 45
( c3 M1Q k1e4 1e4; c3 M1Q k1 1; c3 M1Q k1e6 1e6 ) &
sleep 45
(
  c4 0 M3 k1e4 1e4 3 NU00
  if "$PY" -I -c "
import json,sys
d=json.load(open(r'$OUT\\NU00_M3_k1e4.json'))['runs']['3']['err_loc']
ok = f\"{d['uniform']:.3e}\" == '3.586e-03' and f\"{d['smooth']:.3e}\" == '3.994e-03'
print('gate', d['uniform'], d['smooth'], 'PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)
" >> NU00_gate.log 2>&1; then
    for s in M3 M1Q; do for k in "k1 1" "k1e4 1e4" "k1e6 1e6"; do set -- $k; c4 0.3 $s $1 $2 3,4 NU03; done; done
  else
    echo "nu gate failed: C4 runs not started" >> NU00_gate.log
  fi
) &
wait
echo "C3/C4 finished $(date +%H:%M:%S)"
