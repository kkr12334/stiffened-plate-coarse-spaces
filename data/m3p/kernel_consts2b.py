"""Follow-up: (i) D-weighted cell moments M1D (weights D*q, q in P1) -- the measurement set produced by the local
spectral problem a(phi,w) = lambda (D phi, w)_K when only its zero modes (= P1) are kept;
(ii) a cell containing two stiff pieces; (iii) the smallest eigenvalues of that local spectral problem."""
import sys, numpy as np, scipy.linalg as sla
sys.path.insert(0, sys.argv[1])
from plate_t1 import Line
r = 16
def mats(bands, kappa):
    Dy = np.ones(r)
    for j0, j1 in bands: Dy[j0:j1] = kappa
    lx = Line(r, np.ones(r)); ly = Line(r, Dy); l1 = Line(r, np.ones(r)); d = lambda m: m.toarray()
    A = np.kron(d(lx.K2), d(ly.M)) + 2*np.kron(d(lx.K1), d(ly.K1)) + np.kron(d(lx.M), d(ly.K2))
    MD = np.kron(d(lx.M), d(ly.M)); M1 = np.kron(d(lx.M), d(l1.M))
    return lx, ly, l1, A, MD, M1
def ca(bands, kappa, mset):
    lx, ly, l1, A, MD, M1 = mats(bands, kappa)
    rows = []
    if mset in ('M1', 'M3'):
        rows += [np.kron(lx.load(lambda x: (x-.5)**a), l1.load(lambda y: (y-.5)**b)) for a, b in [(0,0),(1,0),(0,1)]]
    if mset == 'M1D':   # weights D*q (Line.load ignores element weights, so weight the y-integral element by element)
        Dy = np.ones(r)
        for j0, j1 in bands: Dy[j0:j1] = kappa
        def loadD(fun):
            out = np.zeros(l1.N)
            for e in range(r): out += Dy[e]*l1.load(fun, e/r, (e+1)/r)
            return out
        rows += [np.kron(lx.load(lambda x: (x-.5)**a), loadD(lambda y: (y-.5)**b)) for a, b in [(0,0),(1,0),(0,1)]]
    if mset in ('M3', 'M3P'):
        for j0, j1 in bands:
            y0, y1 = j0/r, j1/r; yc = (y0+y1)/2; w = y1-y0
            rows += [np.kron(lx.load(lambda x: (x-.5)**a), l1.load(lambda y: ((y-yc)/w)**b, y0, y1)) for a, b in [(0,0),(1,0),(0,1)]]
    Phi = np.array(rows); Z = sla.null_space(Phi); Az = Z.T@A@Z; Az = (Az+Az.T)/2
    return len(rows), float(np.sqrt(sla.eigh(Z.T@MD@Z, Az, eigvals_only=True).max()))
kap = [1, 1e2, 1e4, 1e6]
for bands, name in [([(6, 10)], 'one piece, centred'), ([(2, 6)], 'one piece, off-centre'), ([(2, 5), (10, 13)], 'two pieces in the cell')]:
    print(f'\n{name}: c_a for kappa = {kap}')
    for mset in ['M1', 'M1D', 'M3', 'M3P']:
        res = [ca(bands, k, mset) for k in kap]; cs = [c for _, c in res]
        print(f'  {mset:4s} dim {res[0][0]:2d}  ' + '  '.join(f'{c:9.3e}' for c in cs) + f'   slope(1e4->1e6) = {np.log10(cs[-1]/cs[-2])/2:+.3f}')
    continue
    print('  smallest eigenvalues of a(phi,w) = lambda (D phi, w) on the cell (free boundary):')
    for k in kap:
        _, _, _, A, MD, _ = mats(bands, k)
        ev = sla.eigh(A, MD, eigvals_only=True, subset_by_index=[0, 8])
        print(f'    kappa={k:7.0e}: ' + ' '.join(f'{e:9.2e}' for e in ev))
