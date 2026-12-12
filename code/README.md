# code/

| File | Contents |
|---|---|
| `plate_t1.py` | Clamped plate on (0,1)², Bogner–Fox–Schmit elements, strips, loads, measurement sets M1, M1Q, M2, M3 |
| `lift2.py` | The lifting R = R̃ + B(I − ΦR̃) of Section 4 (glued local minimizers plus bubble correction) |
| `lod.py`, `lod2.py`, `lod3.py` | Element correctors (`lod3.py` is the memory-lean version used by the runner) |
| `solvers.py` | Diagonally scaled sparse direct solvers with iterative refinement |
| `t3_lod.py` | Runner: ideal and localized errors for one configuration, written to a JSON record |
| `b_checks.py` | Accuracy checks of the solvers and the lifting norms (`B123_*.json`, `B4.json`) |
| `g_consts.py` | Interpolation constants and the one-cell bubble constant (`G.json`) |
| `check_lemma1.py` | One-cell check of the kernel inequality (`check_lemma1.json`) |
| `consts.py` | Exact reference constants (sympy) |
| `table3.py` | Prints a summary of run records |
| `run_kaggle.sh` | Script of the h = 1/256 runs, kept as run |

The seven files hashed in each record are those imported by `t3_lod.py`. Usage and the mapping from records to
tables are in the top-level `README.md`.
