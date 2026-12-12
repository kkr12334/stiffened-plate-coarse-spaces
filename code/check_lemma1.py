"""Numerical check of Lemma 1' on one cell (unit square, free boundary, BFS space):
   c_a = sup ||D^1/2 v|| / ||v||_a,  c_b = sup ||D^1/2 grad v|| / ||v||_a over the kernel of the cell measurements.
   Proved for M3: c_a <= 2/pi^2 = 0.2026, c_b <= sqrt(12/5)/pi = 0.4931 for every kappa >= 1."""
import os, sys, json, numpy as np, scipy.linalg as sla
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plate_t1 import Line
def case(r, j0, j1, kappa, mset):
    Dy = np.ones(r); Dy[j0:j1] = kappa
    lx = Line(r, np.ones(r)); ly = Line(r, Dy); l1 = Line(r, np.ones(r))
    d = lambda m: m.toarray()
    A = np.kron(d(lx.K2), d(ly.M)) + 2*np.kron(d(lx.K1), d(ly.K1)) + np.kron(d(lx.M), d(ly.K2))
    MD = np.kron(d(lx.M), d(ly.M)); MG = np.kron(d(lx.K1), d(ly.M)) + np.kron(d(lx.M), d(ly.K1))
    one = lambda s: 1+0*s; y0, y1 = j0/r, j1/r; yc = (y0+y1)/2; w = y1-y0
    rows = [np.kron(lx.load(one), l1.load(one)), np.kron(lx.load(lambda x: x-0.5), l1.load(one)),
            np.kron(lx.load(one), l1.load(lambda y: y-0.5))]
    if mset in ('M2', 'M3'):
        rows += [np.kron(lx.load(one), l1.load(one, y0, y1)), np.kron(lx.load(lambda x: x-0.5), l1.load(one, y0, y1))]
    if mset == 'M3':
        rows.append(np.kron(lx.load(one), l1.load(lambda y: (y-yc)/w, y0, y1)))
    Phi = np.array(rows)
    Z = sla.null_space(Phi)
    Az = Z.T@A@Z; Az = (Az+Az.T)/2
    ca = np.sqrt(sla.eigh(Z.T@MD@Z, Az, eigvals_only=True).max())
    cb = np.sqrt(sla.eigh(Z.T@MG@Z, Az, eigvals_only=True).max())
    return float(ca), float(cb)
out = []
for (r, j0, j1) in [(8, 2, 6), (16, 4, 12), (16, 6, 10), (12, 4, 8)]:
    for mset in ['M3', 'M2', 'M1']:
        row = {'r': r, 'j0': j0, 'j1': j1, 'mset': mset}
        for kappa in [1, 1e2, 1e4, 1e6]:
            row[f'{kappa:.0e}'] = case(r, j0, j1, kappa, mset)
        out.append(row)
        print(r, j0, j1, mset, ' '.join(f"{k}: ca={v[0]:.4f} cb={v[1]:.4f}" for k, v in row.items() if k[0] == '1'), flush=True)
json.dump(out, open('check_lemma1.json', 'w'), indent=1)
print('bounds: ca <= %.4f, cb <= %.4f' % (2/np.pi**2, np.sqrt(12/5)/np.pi))
