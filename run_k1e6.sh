#!/bin/bash
# Release 1.0 runs made on 17 Nov 2026: smoke test + contrast 1e6 at h = 1/128 (all four measurement sets, ell = 2,3,4).
set -euo pipefail
cd "$(dirname "$0")/code"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
run() { python3 t3_lod.py --nf 128 --nc 16 --geom w32 --kappa "$1" --mset "$2" --ells "$3" --lifting lift2 --out "../runs/$4.json" 2>&1 | tee "../runs/$4.log"; }
"$@"
