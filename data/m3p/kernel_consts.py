"""One-cell kernel constants c_a = sup ||D^1/2 v|| / ||v||_a over ker(Phi_K) (unit cell, free boundary, BFS, D = D(y)).
Sets: M1 (cell P1), M1Q (+ cell quadratics), M1C (+ cell quadratics and cubics), M2 (M1 + piece {1,s}),
M3 (M1 + piece P1), M3P (piece P1 only, no cell moments: same dimension as M1).
Prediction (necessity argument): every set whose piece-supported part is not unisolvent on P1(piece) has c_a >= c kappa^(1/2);
M3 and M3P bounded uniformly in kappa."""
import sys, numpy as np, scipy.linalg as sla
sys.path.insert(0, sys.argv[1])
from plate_t1 import Line
def case(r, j0, j1, kappa, mset):
    Dy = np.ones(r); Dy[j0:j1] = kappa
    lx = Line(r, np.ones(r)); ly = Line(r, Dy); l1 = Line(r, np.ones(r))
    d = lambda m: m.toarray()
    A = np.kron(d(lx.K2), d(ly.M)) + 2*np.kron(d(lx.K1), d(ly.K1)) + np.kron(d(lx.M), d(ly.K2))
    MD = np.kron(d(lx.M), d(ly.M))
    y0, y1 = j0/r, j1/r; yc = (y0+y1)/2; w = y1-y0
    cell = lambda a, b: np.kron(lx.load(lambda x: (x-0.5)**a), l1.load(lambda y: (y-0.5)**b))
    piece = lambda a, b: np.kron(lx.load(lambda x: (x-0.5)**a), l1.load(lambda y: ((y-yc)/w)**b, y0, y1))
    deg = {'M1': 1, 'M1Q': 2, 'M1C': 3, 'M2': 1, 'M3': 1}
    rows = []
    if mset != 'M3P':
        rows += [cell(a, b) for a in range(4) for b in range(4) if a+b <= deg[mset]]
    if mset in ('M2', 'M3', 'M3P'):
        rows += [piece(0, 0), piece(1, 0)]
        if mset != 'M2': rows.append(piece(0, 1))
    Phi = np.array(rows); Z = sla.null_space(Phi)
    Az = Z.T@A@Z; Az = (Az+Az.T)/2
    return len(rows), float(np.sqrt(sla.eigh(Z.T@MD@Z, Az, eigvals_only=True).max()))
r = 16
kap = [1, 1e2, 1e4, 1e6]
print('c_a on one cell (H = 1), r = 16; strip rows [j0, j1); columns kappa =', kap)
for (j0, j1, name) in [(6, 10, 'centred, w=H/4'), (2, 6, 'off-centre, w=H/4'), (0, 4, 'on cell edge, w=H/4'), (8, 16, 'upper half, w=H/2')]:
    print(f'\n{name}')
    for mset in ['M1', 'M1Q', 'M1C', 'M2', 'M3', 'M3P']:
        res = [case(r, j0, j1, k, mset) for k in kap]
        cs = [c for _, c in res]
        slope = np.log10(cs[-1]/cs[-2])/2
        print(f'  {mset:4s} dim {res[0][0]:2d}  ' + '  '.join(f'{c:9.3e}' for c in cs) + f'   d log c / d log kappa (1e4->1e6) = {slope:+.3f}', flush=True)
