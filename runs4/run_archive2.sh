#!/bin/bash
# 11 Dec 2026, 15:20 IST: the remaining Table 14 rows of run_archive.sh, split into two lanes so that they finish
# sooner (at most two jobs at a time, as before). run_archive.sh was stopped after it had started "32 M3"; that
# job ran to the end on its own. Lane A waits for it, then runs "32 M1"; lane B runs the four smaller rows.
cd "$(dirname "$0")/.."
PY=${PY:-python}  # <local> virtual environment
WAITPID=${WAITPID:-}
(
  [ -n "$WAITPID" ] && powershell -NoProfile -Command "Wait-Process -Id $WAITPID -ErrorAction SilentlyContinue"
  for c in "32 M1"; do set -- $c
    "$PY" tools/archive_dev_values.py liftnorm $1 $2 runs4/LIFTNORM_$1_$2.json > runs4/LIFTNORM_$1_$2.log 2>&1; echo "liftnorm $1 $2 rc=$?"
  done
) &
for c in "16 M1" "8 M1" "16 M1Q" "16 M2"; do set -- $c
  "$PY" tools/archive_dev_values.py liftnorm $1 $2 runs4/LIFTNORM_$1_$2.json > runs4/LIFTNORM_$1_$2.log 2>&1; echo "liftnorm $1 $2 rc=$?"
done
wait; echo ALL DONE
