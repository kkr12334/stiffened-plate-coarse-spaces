"""Data of the energy map figure (11 Dec 2026): log10 of the cellwise energy fraction a_K(psi, psi) / a(psi, psi) of
the ideal basis function 'cy' of the cell (8, 8), H = 1/16, h = 1/128, for M1Q and M3 at kappa = 1e4 and 1e6,
read from the archived per-cell energies data/json/decay/DECAY_<set>_k<kappa>_Ecell.npz (tools/decay_diag.py).
Values below 1e-12 are written as -12 (the lower end of the colour scale).
Writes data/figures/heat_cy88.dat and, if the folder paper/tables exists, a copy there for pgfplots.
Columns: x y (cell centres, in units of H) and one column per case; x varies fastest, 16 x 16 cells.
Usage (from the repository root): python tools/make_figure_data.py
"""
import os, shutil
import numpy as np
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
DDIR = os.path.join(ROOT, 'data', 'json', 'decay')
CASES = [('M1Q', 'k1e4'), ('M3', 'k1e4'), ('M1Q', 'k1e6'), ('M3', 'k1e6')]
NC, OWNER, LABEL, FLOOR = 16, (8, 8), 'cy', -12.0
cols = []
for s, k in CASES:
    z = np.load(os.path.join(DDIR, f'DECAY_{s}_{k}_Ecell.npz'))
    E, own, lab = z['Ecell'], z['owner'], z['label']
    j = [i for i in range(len(lab)) if tuple(own[i]) == OWNER and str(lab[i]) == LABEL]
    assert len(j) == 1, (s, k, j)
    frac = E[j[0]] / E[j[0]].sum()                       # cell index = cx * NC + cy (decay_diag.py)
    cols.append(np.maximum(np.log10(np.maximum(frac, 1e-300)), FLOOR).reshape(NC, NC))   # [cx, cy]
os.makedirs(os.path.join(ROOT, 'data', 'figures'), exist_ok=True)
out = os.path.join(ROOT, 'data', 'figures', 'heat_cy88.dat')
with open(out, 'w', newline='\n') as f:
    f.write('x y ' + ' '.join(f'{s}{k}' for s, k in CASES) + '\n')
    for cy in range(NC):
        for cx in range(NC):
            f.write(f'{cx + 0.5} {cy + 0.5} ' + ' '.join('%.4f' % c[cx, cy] for c in cols) + '\n')
print('wrote', os.path.relpath(out, ROOT))
if os.path.isdir(os.path.join(ROOT, 'paper', 'tables')):
    shutil.copy2(out, os.path.join(ROOT, 'paper', 'tables', 'heat_cy88.dat'))
    print('copied to paper/tables/heat_cy88.dat')
