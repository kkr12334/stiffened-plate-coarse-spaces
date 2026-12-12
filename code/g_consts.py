"""Part G: G1 reference interpolation constants; G2 discrete bubble constant on one coarse cell (H=1, scale-invariant)."""
import numpy as np, scipy.linalg as sla, json, time, sys
from plate_t1 import Line

def g1():
    """shifted Legendre basis on [0,1] (degree<=5 per variable), Gauss 8 points (exact to degree 15)."""
    gp, gw = np.polynomial.legendre.leggauss(8); gp = (gp+1)/2; gw = gw/2
    L = [np.polynomial.legendre.Legendre.basis(i, domain=[0, 1]) for i in range(6)]
    V = np.array([l(gp) for l in L]).T; dV = np.array([l.deriv()(gp) for l in L]).T; ddV = np.array([l.deriv(2)(gp) for l in L]).T
    M0 = V.T @ (gw[:, None]*V); M1 = dV.T @ (gw[:, None]*dV); M2 = ddV.T @ (gw[:, None]*ddV)
    Hm = np.array([[1, 0, -3, 2], [0, 1, -2, 1], [0, 0, 3, -2], [0, 0, -1, 1]], float)
    cub = [np.polynomial.Polynomial(Hm[i]) for i in range(4)]
    J = np.zeros((6, 6))
    for j, l in enumerate(L):
        d = [l(0.), l.deriv()(0.), l(1.), l.deriv()(1.)]
        q = sum(di*c for di, c in zip(d, cub)).convert(kind=np.polynomial.Legendre, domain=[0, 1]).coef
        J[:len(q), j] = q
    K = np.kron(M2, M0) + 2*np.kron(M1, M1) + np.kron(M0, M2); M = np.kron(M0, M0); I = np.kron(J, J)
    rep = float(np.abs(I[:, [a*6+b for a in range(4) for b in range(4)]] - np.eye(36)[:, [a*6+b for a in range(4) for b in range(4)]]).max())
    w, U = np.linalg.eigh(K); nz = w > 1e-10*w.max(); Z = U[:, nz]
    lamI = sla.eigh(Z.T @ I.T @ K @ I @ Z, Z.T @ K @ Z, eigvals_only=True)
    lamL = sla.eigh(I.T @ M @ I, M, eigvals_only=True)
    lam1 = sla.eigh(J.T @ M0 @ J, M0, eigvals_only=True)
    return {'C_I': float(np.sqrt(lamI.max())), 'C_L': float(np.sqrt(lamL.max())), 'C_I2': float(lamI.max()), 'C_L2': float(lamL.max()),
            'nullK_dim': int((~nz).sum()), 'Q3_reproduction_err': rep, 'C_L2_1D': float(lam1.max()),
            'basis': 'shifted Legendre, monomial basis gave same C_I and C_L2=4899.998 (conditioning)'}

def solve_refined(A, B, nref=3):
    """scaled Cholesky + refinement with residual computed in longdouble; returns X, rel residual (longdouble)."""
    d = 1/np.sqrt(np.diag(A)); As = A*d[:, None]*d[None, :]
    c = sla.cho_factor(As)
    X = d[:, None]*sla.cho_solve(c, d[:, None]*B)
    AL = A.astype(np.longdouble); BL = B.astype(np.longdouble)
    for _ in range(nref):
        Rr = (BL - AL @ X.astype(np.longdouble)).astype(float)
        X = X + d[:, None]*sla.cho_solve(c, d[:, None]*Rr)
    Rr = BL - AL @ X.astype(np.longdouble)
    return X, float(np.linalg.norm(Rr.astype(float))/np.linalg.norm(B))

def g2_case(r, j0, j1, kappa, mset):
    Dy = np.ones(r); Dy[j0:j1] = kappa
    lx = Line(r, np.ones(r)); ly = Line(r, Dy); l1 = Line(r, np.ones(r))
    A = (np.kron(lx.K2.toarray(), ly.M.toarray()) + 2*np.kron(lx.K1.toarray(), ly.K1.toarray())
         + np.kron(lx.M.toarray(), ly.K2.toarray()))
    MD = np.kron(lx.M.toarray(), ly.M.toarray())
    one = lambda s: 1+0*s; y0, y1 = j0/r, j1/r; yc = (y0+y1)/2; w = y1-y0
    rows = [np.kron(lx.load(one), l1.load(one)), np.kron(lx.load(lambda x: x-0.5), l1.load(one)),
            np.kron(lx.load(one), l1.load(lambda y: y-0.5))]
    if mset in ('M2', 'M3'):
        rows += [np.kron(lx.load(one), l1.load(one, y0, y1)), np.kron(lx.load(lambda x: x-0.5), l1.load(one, y0, y1))]
    if mset == 'M3':
        rows.append(np.kron(lx.load(one), l1.load(lambda y: (y-yc)/w, y0, y1)))
    Phi = np.array(rows); Phi /= np.linalg.norm(Phi, axis=1)[:, None]
    NY = ly.N; g = np.arange(lx.N*NY); ix = (g // NY)//2; iy = (g % NY)//2
    inn = np.where((ix >= 1) & (ix <= r-1) & (iy >= 1) & (iy <= r-1))[0]
    A0 = A[np.ix_(inn, inn)]; P0 = Phi[:, inn]
    G0 = P0 @ P0.T; dn = 1/np.sqrt(np.diag(G0)); g0min = float(np.linalg.eigvalsh(G0*dn[:, None]*dn[None, :]).min())
    X, resA = solve_refined(A0, P0.T.copy())
    Einv = P0 @ X; Einv = (Einv+Einv.T)/2
    Y, resM = solve_refined(MD, Phi.T.copy())
    Ninv = Phi @ Y; Ninv = (Ninv+Ninv.T)/2
    # E c = lam N c  <=>  Ninv c' = lam Einv c'  (c' = N c): lam = eig of (Ninv, Einv)
    lam = sla.eigh(Ninv, Einv, eigvals_only=True)
    # cross-check: same via explicit inverses
    E = np.linalg.inv(Einv); N = np.linalg.inv(Ninv); lam2 = sla.eigh((E+E.T)/2, (N+N.T)/2, eigvals_only=True)
    return {'r': r, 'j0': j0, 'j1': j1, 'kappa': kappa, 'mset': mset, 'C_B': float(lam.max()), 'C_B_alt': float(lam2.max()),
            'lam_min': float(lam.min()), 'gram0_min_eig': g0min, 'resid_A0': resA, 'resid_MD': resM,
            'condEinv': float(np.linalg.cond(Einv)), 'condA0_scaled': None}

if __name__ == '__main__':
    out = {'G1': g1()}; print('G1', out['G1'], flush=True)
    out['G2'] = []
    for (r, j0, j1) in [(8, 2, 6), (16, 4, 12), (32, 8, 24), (16, 6, 10), (4, 0, 2), (4, 2, 4), (8, 3, 5)]:
        for mset in ['M3', 'M1', 'M2']:
            for kappa in [1, 1e2, 1e4, 1e6, 1e8]:
                t = time.time(); rec = g2_case(r, j0, j1, float(kappa), mset); rec['time_s'] = round(time.time()-t, 1)
                out['G2'].append(rec)
                print(f"r={r} [{j0},{j1}) {mset} k={kappa:.0e} C_B={rec['C_B']:.4e} alt={rec['C_B_alt']:.4e} g0min={rec['gram0_min_eig']:.2e} resA={rec['resid_A0']:.1e} resM={rec['resid_MD']:.1e}", flush=True)
        json.dump(out, open('G.json', 'w'), indent=1)
