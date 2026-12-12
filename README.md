# Contrast-robust localization of energy-minimizing coarse spaces for stiffened Kirchhoff plates

Code and run records for the article of the same title by Kumar Kaushik Ranjan
(Department of Mechanical Engineering, Tolani Maritime Institute). The LaTeX source of the article is not part of this repository; it is distributed
with the arXiv version of the article.

- Repository: https://github.com/kkr12334/stiffened-plate-coarse-spaces
- Archive (Zenodo): https://doi.org/10.5281/zenodo.25109157
- Version, release date and how to cite: see `CITATION.cff` (GitHub shows it under "Cite this repository").

The article studies energy-minimizing (LOD/gamblet-type) coarse spaces for a clamped Kirchhoff plate whose
rigidity is κ ≫ 1 on aligned stiffener strips. It shows which measurement functionals make the localization
independent of the contrast (affine moments on each coarse cell and on each stiff piece), constructs a
contrast-stable local lifting into the C¹ Bogner–Fox–Schmit space, and proves a qualitative localization
theorem; the experiments compare measurement sets up to κ = 10⁶. The code is a research implementation
for checking the analysis, not an efficient solver.

## Contents

| Path | What it is |
|---|---|
| `code/` | Solver, measurement sets, lifting, correctors and the runner `t3_lod.py` (numpy and scipy only) |
| `certificates/` | `cert_check.py`: exact rational certificates for C_I ≤ 33/8 and C_L ≤ 2/15; `constants_v1.py`: the constant chain of Appendix A |
| `data/json/` | One JSON record per run: configuration, SHA-256 of the source files, results. `data/json/decay/`: decay records and per-cell energies |
| `data/figures/` | Data of the energy map (Figure 5), written by `tools/make_figure_data.py` |
| `data/m3p/` | One-cell kernel constants for six measurement sets and four placements, and a witness of their κ^1/2 growth in the BFS space (scripts and logs) |
| `data/verify/` | Verification of the fine solver (clamped square plate, manufactured solution) |
| `runs/`, `runs2/`, `runs3/` | Run logs, run scripts and the predeclared run plans (`runs2/PLAN_*.txt`, `runs3/PLAN_*.txt`) |
| `runs4/` | Logs and scripts of the recomputations of 11 December 2026 (Tables 11, 14, 19 and 22) |
| `tools/` | `make_tables.py` (tables and figure data from the records), `check_hand_tables.py` (the hand-typed table entries against the records), `archive_dev_values.py` (lifting norms and the preliminary lifting), `make_figure_data.py` (energy map), `decay_diag.py` (decay of the ideal basis), `run_t3_win.py` (Windows launcher) |
| `run_k1e6.sh`, `run2.sh` | Scripts of the runs of 17 and 19 November 2026 |

## Requirements

- Python 3 with numpy and scipy (tested with Python 3.13, numpy 2.5.3 and 2.5.5, scipy 1.18.1; see `requirements.txt`).
  `code/consts.py` also needs sympy; nothing else does.
- No GPU is used. The solvers are sparse direct factorizations on one CPU core per job.

## 1. Rebuild the tables (seconds)

    python tools/make_tables.py            # reads data/json, writes tools/tables/*.tex and tools/tables/*.dat
    python tools/make_figure_data.py       # reads data/json/decay, writes data/figures/heat_cy88.dat

`make_tables.py` uses the standard library only; `--out DIR` writes to DIR instead of `tools/tables`. Every
table built from run records, every number macro in `numbers.tex` and the data of Figures 3 and 4 come from the
JSON records. The files are those of the folder `tables/` of the arXiv source of the article and agree with them
file by file, except that TeX comments (the first line of each `.tex` file) were removed from the arXiv source;
that folder also holds `heat_cy88.dat`. Figures 1 and 2 are drawn in TikZ.

## 2. Check the hand-typed tables and the constants (seconds)

The table entries typed by hand in the LaTeX source are checked against the records. Download the source of the
arXiv version of the article (TeX source), unpack it, and pass its folder (the one with the files `sec_*.tex`):

    python tools/check_hand_tables.py --paper <folder>   # every hand-typed table entry against its record
    python certificates/cert_check.py      # exact rational certificates for 33/8 and 2/15
    python certificates/constants_v1.py    # constants of Table 12 and the radius of Remark 5.4
    python data/m3p/discrete_witness.py code   # witness of the κ^1/2 growth in the BFS space (Tables 1 and 2)

`check_hand_tables.py` checks the hand-typed entries of Tables 1, 2, 3, 12, 13, 14, 15, 19 and 22 (Table 13
against the strip coordinates in `code/t3_lod.py` and `tools/run_t3_win.py`) and exits with status 1 if a printed
entry differs from its record after rounding to the printed digits; where the only record is a rounded log
value, every number that rounds to the logged value must round to the printed one. `cert_check.py` exits with status 1 unless its four certificates hold and its two
sharpness tests fail (line `verdicts:`). It also prints an older constant chain (C_a = 2/π², C_b = √(12/5)/π);
the article uses the sharper values printed by `constants_v1.py`. The certificates are not affected.
`discrete_witness.py` checks in exact arithmetic that the cell moments have full rank on the BFS functions that
vanish on the piece, and compares the resulting lower bound with the computed constants.

## 3. Rerun the experiments (minutes to hours)

The runner refuses to overwrite a record that has a different configuration.

    cd code
    python t3_lod.py --nf 128 --nc 16 --geom w32 --kappa 1e4 --mset M3 --ells 3 --lifting lift2 --out S128.json

Smoke test: this command gives relative energy errors 3.586e-3 (uniform load) and 3.994e-3 (smooth load) at
ℓ = 3 (`data/json/S128_M3_k1e4.json`); 6 to 8 minutes and about 1 GB.

On Windows use the launcher, which only replaces the Unix memory query (the solver files are unchanged):

    python tools/run_t3_win.py --nf 128 --nc 16 --geom w32 --kappa 1e4 --mset M3 --ells 3 --lifting lift2 --out S128.json

Options: `--nf` fine cells per side (h = 1/nf), `--nc` coarse cells per side (H = 1/nc), `--geom` strip layout
(`w32` width 1/32 centred at H = 1/16; `w48`, `w64` narrower strips; `w32top`, the off-centre layout of
Table 9, is defined in `tools/run_t3_win.py`), `--kappa` contrast, `--mset` measurement set (M1, M1Q, M2, M3),
`--ells` corrector radii, `--lifting lift2` (the lifting of Section 4) or `trunc4`/`trunc5` (direct truncation).

### Values recomputed on 11 December 2026

The lifting norms of Table 14, the middle column of Table 19 and most entries of Table 22 had first been computed
with the development code, whose raw output was not kept. They were recomputed with the solver files of this
release (`runs4/run_decay_t22.sh`, `runs4/run_archive.sh`, `runs4/run_archive2.sh`):

    python tools/archive_dev_values.py liftnorm 16 M3 data/json/LIFTNORM_16_M3.json     # one row of Table 14
    python tools/archive_dev_values.py oldlift data/json/OLDLIFT_M3_k1e4.json            # Table 19, middle column
    python tools/archive_dev_values.py oldratio data/json/OLDRATIO_M1_k1_onestrip.json   # the ratios 86 and 65 of Appendix B
    python tools/decay_diag.py --nf 128 --nc 16 --kappa 1e4 --mset M1 --out DECAY_M1_k1e4.json   # one entry of Table 22

The scripts wrote the records to `runs4/`; they were moved unchanged to `data/json/` (the logs stay in `runs4/`),
and `oldratio` was run by hand with the command above. A row of Table 14 takes 5 to 14 minutes at H = 1/8 and
1/16 and 20 to 47 minutes at H = 1/32, with about 1.2 GB; `oldlift` takes about 10 minutes. On Windows,
`archive_dev_values.py` needs no launcher. The recomputed values agree with the printed ones to every printed
digit (`tools/check_hand_tables.py`).

### Which records make which table

| Table / figure | Records (`data/json/`) | Produced by |
|---|---|---|
| 1 (kernel inequality check) | `check_lemma1.json` | `code/check_lemma1.py` |
| 2 (four placements) | `data/m3p/kernel_consts.log`, `data/m3p/discrete_witness.log` | `data/m3p/kernel_consts.py`, `data/m3p/discrete_witness.py` |
| 3 (proved and computed constants) | constants: `certificates/constants_v1.py`; computed values: `LIFTNORM_*_M3`, `G.json` | |
| 4, 16, 18 (κ = 10⁴, other loads, ratios) | `C_{M1,M1Q,M2,M3}_k1e4`, `C6_*_k1e6` | `t3_lod.py --nf 128 --nc 16 --geom w32` |
| 5, 17 (κ = 10⁶) | `C6_{M1,M1Q,M2,M3}_k1e6` | `run_k1e6.sh` |
| 6 (κ = 1 controls) | `K1_{M3,M1Q}_k1` | `run2.sh` |
| 7, Figure 3 (H = 1/32, κ = 10⁴) | `H32_128_{M3,M1Q}_k1e4` | `run2.sh` (plan `runs2/PLAN_H32_SWEEP.txt`) |
| 8 (H = 1/32, κ = 1 and 10⁶) | `H32_128_{M3,M1Q}_{k1,k1e6}` | `runs3/run_c2.sh` (plan `runs3/PLAN_C2_2026-11-26.txt`) |
| 9 (off-centre, one row) | `P16top_{M3,M1Q}_{k1,k1e4,k1e6}` | `runs3/run_c3_c4.sh` (plan `runs3/PLAN_C3_C4_2026-11-30.txt`) |
| 10 (Poisson ratio 0.3) | `NU03_{M3,M1Q}_{k1,k1e4,k1e6}`, gate `NU00_M3_k1e4` | `runs3/run_c3_c4.sh` (with a plate class not in this release; see below) |
| Figure 4 (error against ℓ) | the records of Tables 4 to 9 | `tools/make_tables.py` |
| 11 (tails over the whole basis) | `decay/DECAY_*` | `tools/decay_diag.py` (plan `runs3/PLAN_C1_2026-11-26.txt`; M1Q at κ = 1 and 10⁶: `runs4/run_archive.sh`) |
| Figure 5 (energy map) | `decay/DECAY_{M1Q,M3}_{k1e4,k1e6}_Ecell.npz` | `tools/make_figure_data.py` |
| 12 (constants) | `G.json` (estimate of C_I) | `certificates/constants_v1.py`, `certificates/cert_check.py` |
| 13 (resolution parameter δ) | strip coordinates in `code/t3_lod.py` and `tools/run_t3_win.py`, exact | `tools/check_hand_tables.py` |
| 14 (lifting norms) | `LIFTNORM_{8,16,32}_{M1,M3}`, `LIFTNORM_16_{M1Q,M2}`; also `B4.json` (H = 1/16, M3, κ ≤ 10², with the bubble term) | `tools/archive_dev_values.py liftnorm` (`code/b_checks.py` for `B4.json`) |
| 15 (one-cell bubble constant) | `G.json` (G2) | `code/g_consts.py` |
| 19 (matched support) | `D_M3_k1e4_trunc4`, `D_M3_k1e4_trunc5`, `C_M3_k1e4`; middle column `OLDLIFT_M3_k1e4` | `t3_lod.py --lifting trunc4/trunc5`; `tools/archive_dev_values.py oldlift` |
| 20 (three meshes) | `C_*_k1e4`, `E192_*`, `E256_*`, `K128_M3_k1e4` | `t3_lod.py --nf 192/256` (`code/run_kaggle.sh` for h = 1/256) |
| 21 (strip widths) | `F192_*` (`w48`), `F256_*` (`w64`) | `t3_lod.py` |
| 22 (tails of one basis function) | `decay/DECAY_*` | `tools/decay_diag.py` (`runs4/run_decay_t22.sh` and `runs4/run_archive.sh` for the entries other than M3 and M1Q at κ = 10⁴) |
| Appendix B, ratios ‖R Φu‖/‖u‖ of the preliminary lifting | `OLDRATIO_M1_k1_onestrip`, `OLDLIFT_M3_k1e4` | `tools/archive_dev_values.py oldratio`, `oldlift` |

Run times on the machines used: h = 1/128 jobs 6 to 8 minutes for one radius and about 1 GB; H = 1/32 jobs
(four radii) 30 to 61 minutes and up to 2.4 GB; h = 1/256 jobs 55 to 64 minutes and more than 6 GB.

Table 10 (Poisson ratio): these runs replaced the plate class of the runner by one with the energy D[(1−ν)∇²u:∇²v + ν Δu Δv] in every operator (the global matrix, the cell stiffnesses of the lifting and the correctors, and the error norm); the seven solver files in `code/` were unchanged. That plate class and its launcher belong to a companion study and are not part of this release, so Table 10 can be rebuilt from its records, which name the plate class and store its SHA-256, but not rerun from this repository. The recorded parameters of all six runs are in runs3/run_c3_c4.sh. With ν = 0 the same set-up reproduced the smoke-test values (`runs3/NU00_gate.log`).

## Provenance

The v1.12h distribution removes a parenthetical in the opening description of
code/plate_t1.py. Its executable Python syntax is unchanged. Archived runs
record SHA-256 cbb979d2e4285528447984ad67933371a723682ba37351f28da25f8c3af51b45 for that file. The distributed copy has SHA-256
1e0196d382879321a17204d526ac65caae054d90fa8678f877b60956ad46c6e8. The run records retain their original hashes.


- Each record of the runner `t3_lod.py` stores the SHA-256 of the seven source files it imports. The records
  `C_*`, `D_*`, `E*`, `F*`, `K128_*` and `V_lean_*` were produced on 15 and 16 November 2026 with the runner as it
  was then. Relative to the archived solver revision, the differing runner was `t3_lod.py`, whose later changes record peak memory and
  run time only (the smoke test reproduces the historical values to the printed digits). All later runner records
  (`C6_*`, `H32_*`, `K1_*`, `P16top_*`, `P32_*`, `NU*`, `S128_*`) match all seven files of the archived solver revision. The records of the
  auxiliary scripts (`B*`, `G`, `check_lemma1`, `decay/`) store no hashes. The records of
  `tools/archive_dev_values.py` (`LIFTNORM_*`, `OLDLIFT_*`, `OLDRATIO_*`, 11 December 2026) store the SHA-256 of
  the solver files they import; they match the archived solver revision except `code/plate_t1.py`, whose
  distributed copy differs only in the docstring (see above).
- Machines: the runs were made from the same source files on three machines. A Kaggle notebook: the h = 1/256
  runs and a repeat of one h = 1/128 run. A Windows computer: the H = 1/32 runs at κ = 1 and 10⁶, the runs of
  Tables 9 and 10, the decay computation and the recomputations of 11 December 2026 in `runs4/` (the runner
  through `tools/run_t3_win.py`). A Linux machine: the other runs at h = 1/128 and 1/192, among them the
  H = 1/32 runs at κ = 10⁴. Agreement between machines is reproduction with the same
  implementation, not independent validation.
- Hand-typed values: every table entry typed in the LaTeX source (Tables 1, 2, 3, 12, 13, 14, 15, 19 and 22) is
  checked by `tools/check_hand_tables.py`. Three groups of appendix values were first computed while the code was
  developed, and their raw outputs were not kept: the lifting norms of Table 14 other than M3 at H = 1/16 and
  κ ≤ 10² (and the ranges taken from them in Table 3), the entries of Table 22 other than M3 at κ = 1, 10⁴, 10⁶
  and M1Q at κ = 10⁴, and the middle column of Table 19. They were recomputed on 11 December 2026 (`runs4/`) and
  agree with every printed digit. The ratios 86 and 65 of Appendix B were first measured by a stage-1 script for
  M1 with one strip at κ = 1; `archive_dev_values.py oldratio` repeats that setting.
- Docstrings of some scripts quote the constants and table numbers of earlier drafts (for example
  `code/check_lemma1.py` quotes the older bounds 2/π² and √(12/5)/π); the article and `constants_v1.py` are
  authoritative.
- Local directory prefixes in logs and run scripts were replaced by `<local>`; nothing else in the logs was changed.
- The predeclared plans in `runs2/` and `runs3/` are kept as written before the runs, except that the source of
  one agreed item was deleted from the second line of `runs3/PLAN_C1_2026-11-26.txt` on 11 December 2026, and the
  file name of the working note cited for the criterion of `runs3/PLAN_C2_2026-11-26.txt` was replaced by its
  date on 12 December 2026.

## What the records do and do not establish

- Errors are relative to the fine-scale solution on the same mesh, not to the continuum solution.
- The tested strip widths (H/2, H/3, H/4) and placements do not establish uniformity in the width or placement.
- The constants of the theorems are proved; the computed one-cell values only show how far from sharp they are.

## Licence

Code (`code/`, `tools/`, `certificates/`, the scripts in `data/`, the shell scripts): MIT licence, see
`LICENSE`. Run records, figure data, logs and plans (`data/` except its scripts, `runs*/` except the shell
scripts): Creative Commons Attribution 4.0 International, see `LICENSE-CC-BY-4.0.md`.
