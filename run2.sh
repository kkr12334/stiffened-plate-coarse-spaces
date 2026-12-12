#!/bin/bash
# 19 Nov 2026: H-refinement pilot (fixed physical strips) and kappa = 1 controls, release-1.0 code.
set -euo pipefail
cd "$(dirname "$0")/code"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
run() { python3 t3_lod.py --nf "$1" --nc "$2" --geom w32 --kappa "$3" --mset "$4" --ells "$5" --lifting lift2 --out "../runs2/$6.json" 2>&1 | tee "../runs2/$6.log"; }
"$@"
