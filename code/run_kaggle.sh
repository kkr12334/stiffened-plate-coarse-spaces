#!/bin/bash
# Run from inside this folder. One job at a time. CPU + RAM only (scipy sparse direct solvers; a GPU is not used).
# Needs roughly 8-10 GB RAM per h=1/256 job; each job roughly 40-90 min on 2-4 cores.
set -x
export OMP_NUM_THREADS=4
run() { python3 t3_lod.py --nf $1 --nc 16 --geom $2 --kappa $3 --mset $4 --ells $5 --lifting lift2 --out $6.json 2>&1 | tee $6.log; }
# 0. smoke test (about 6 min): must reproduce results_reference/C_M3_k1e4.json at ell=3 (uniform 3.586e-3, smooth 3.994e-3)
run 128 w32 1e4 M3 3 K128_M3_k1e4
# 1. second mesh h=1/256, strip width H/2
run 256 w32 1e4 M3  3 E256_M3_k1e4
run 256 w32 1e4 M1Q 3 E256_M1Q_k1e4
run 256 w32 1e4 M1  3 E256_M1_k1e4
# 2. thin strip, width H/4, h=1/256
run 256 w64 1e4 M3  3 F256_M3_k1e4
run 256 w64 1e4 M1Q 3 F256_M1Q_k1e4
