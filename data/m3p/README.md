# One-cell kernel constants (20 November 2026)

What was computed: on one coarse cell (H = 1, free boundary, BFS with r = 16, D = D(y)), the constant

c_a = sup ‖D^{1/2} v‖ / ‖v‖_a over the kernel of the cell measurements,

for several measurement sets, strip placements and κ. These are kernel-inequality constants only, not localization errors.

- `kernel_consts.py` → `kernel_consts.log`
  - Sets: M1, M1Q, M1C (cell moments up to degree 3), M2, M3, M3P (piece P1 moments only).
  - Four strip placements.
- `kernel_consts2b.py` → `kernel_consts2b.log`
  - Sets: M1, M1D (D-weighted cell P1 moments), M3, M3P.
  - One centred piece, one off-centre piece, and two pieces in one cell.
- `discrete_witness.py` → `discrete_witness.log` (9 December 2026)
  - Shows that the κ^1/2 growth of M1, M1Q, M1C and M2 is a property of the BFS space itself, not only of H²(K).
  - Exact rational check: the cell moments have full rank on the span S_h of the BFS functions at the nodes outside the closed piece (these vanish on the piece). So for every affine p (for M2: the tilt t) there is s in S_h with p + s in the discrete kernel, equal to p on the piece, with energy independent of κ.
  - Floating point: the resulting lower bound c_w κ^1/2 (c_w from the minimal-energy s), compared with the direct computation at κ = 10⁶. The four placements above and the cell of Table 1 (r = 8, width H/2).
  - Also the full-precision values checked by `tools/check_hand_tables.py` for these sets in Table 2.
- `kernel_consts2_spectra.log`: output of the first version, `kernel_consts2.py`, which is not kept.
  - **Its M1D rows are invalid.** `Line.load` ignores the element weights, so that version computed M1 a second time. The corrected run is `kernel_consts2b`.
  - Only its eigenvalue lines are used: the smallest eigenvalues of a(φ,w) = λ(Dφ,w) on the cell.

Run: `python3 -I kernel_consts.py <path to code/>` (seconds to a few minutes).
