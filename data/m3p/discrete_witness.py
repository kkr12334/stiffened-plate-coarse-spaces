"""Discrete witness for the growth of the one-cell kernel constant (9 Dec 2026).

Proposition 3.4 gives a lower bound for the kernel constant over H^2(K).  A lower bound for a supremum over H^2(K)
does not transfer by itself to the BFS space of the computations (kernel_consts.py, check_lemma1.py).  This script
builds the witness inside that BFS space.

Setting as in kernel_consts.py: one cell K = (0,1)^2, free boundary, BFS with r elements per side, one piece
P = (0,1) x (j0/r, j1/r), D = kappa on P and 1 elsewhere, cell moments against (x-1/2)^a (y-1/2)^b.
S_h = BFS functions whose four nodal values vanish at every node of the closed piece (rows j0..j1).  Every s in S_h
vanishes on P.  For an affine p put v = p + s with s in S_h and (cell moments of s) = -(cell moments of p).  Then
v is in the discrete kernel, v = p on P, Hess v = 0 on P, a_K(v)^2 = ||Hess s||^2 (independent of kappa) and
||D^1/2 v||^2 >= kappa ||p||_P^2, so the discrete constant is at least kappa^(1/2) c_w with
c_w = sup over affine p != 0 of ||p||_P / min{ ||Hess s|| : s in S_h, p + s satisfies the cell moments }
(c_* in the paper, Section 3, paragraph "Placement of the piece").  The minimum is taken for each p over the s that
match it; the generalized eigenvalue problem (W, E) in witness_constant computes exactly this supremum.

Part 1 (exact, fractions): rank of the cell moments on S_h.  Full rank means a matching s exists for every p
(sets M1, M1Q, M1C).  For M2 the piece moments against 1 and s vanish on S_h, so p must have zero piece moments
against 1 and s: p = t = y - y_c (the transverse tilt); the cell part needs full rank as well.
Part 2 (floating point): c_w, compared with c_a(kappa)/kappa^(1/2) of the direct computation at kappa = 10^6.

Run: python -I discrete_witness.py <path to code/>     (from the repository root: python data/m3p/discrete_witness.py code)
"""
import sys
from fractions import Fraction as F
from math import comb
import numpy as np, scipy.linalg as sla
sys.path.insert(0, sys.argv[1])
from plate_t1 import Line


# ---------- part 1: exact moments of the 1D Hermite basis ----------
def herm_local(h):
    """local shape functions on [0,1] (t), as coefficient lists in t, scaled so that dofs are value and derivative."""
    return [[F(1), F(0), F(-3), F(2)], [F(0), h, -2 * h, h], [F(0), F(0), F(3), F(-2)], [F(0), F(0), -h, h]]


def moments_1d(r, amax):
    """mom[a][(node, d)] = int_0^1 phi_{node,d}(x) (x - 1/2)^a dx, exact."""
    h = F(1, r); N = herm_local(h); mom = [dict() for _ in range(amax + 1)]
    for e in range(r):
        x0 = e * h
        for loc, (node, d) in enumerate([(e, 0), (e, 1), (e + 1, 0), (e + 1, 1)]):
            for a in range(amax + 1):
                # (x - 1/2)^a with x = x0 + h t:  sum_k C(a,k) (x0 - 1/2)^(a-k) h^k t^k
                poly = [comb(a, k) * (x0 - F(1, 2)) ** (a - k) * h ** k for k in range(a + 1)]
                val = sum(cn * cp / (m + n + 1) for m, cn in enumerate(N[loc]) for n, cp in enumerate(poly))
                mom[a][(node, d)] = mom[a].get((node, d), F(0)) + h * val
    return mom


def exact_rank(rows):
    rows = [list(r) for r in rows]; rank = 0; ncol = len(rows[0])
    for c in range(ncol):
        piv = next((i for i in range(rank, len(rows)) if rows[i][c] != 0), None)
        if piv is None: continue
        rows[rank], rows[piv] = rows[piv], rows[rank]
        for i in range(len(rows)):
            if i != rank and rows[i][c] != 0:
                f = rows[i][c] / rows[rank][c]
                rows[i] = [x - f * y for x, y in zip(rows[i], rows[rank])]
        rank += 1
        if rank == len(rows): break
    return rank


DEG = {'M1': 1, 'M1Q': 2, 'M1C': 3, 'M2': 1}


def exact_cell_rank(r, j0, j1, mset):
    mom = moments_1d(r, 3)
    cols = [(i, dx, j, dy) for i in range(r + 1) for dx in (0, 1) for j in range(r + 1) if j < j0 or j > j1 for dy in (0, 1)]
    ab = [(a, b) for a in range(4) for b in range(4) if a + b <= DEG[mset]]
    rows = [[mom[a][(i, dx)] * mom[b][(j, dy)] for (i, dx, j, dy) in cols] for (a, b) in ab]
    return exact_rank(rows), len(ab), len(cols)


# ---------- part 2: floating-point witness constant ----------
def witness_constant(r, j0, j1, mset):
    lx = Line(r, np.ones(r)); d = lambda m: m.toarray()
    A = np.kron(d(lx.K2), d(lx.M)) + 2 * np.kron(d(lx.K1), d(lx.K1)) + np.kron(d(lx.M), d(lx.K2))   # D = 1
    NY = lx.N
    Dp = np.zeros(r); Dp[j0:j1] = 1; lp = Line(r, Dp)
    MP = np.kron(d(lx.M), d(lp.M))                                         # L2(P) mass
    cell = lambda a, b: np.kron(lx.load(lambda x: (x - 0.5) ** a), lx.load(lambda y: (y - 0.5) ** b))
    C = np.array([cell(a, b) for a in range(4) for b in range(4) if a + b <= DEG[mset]])
    S = np.array([gx * NY + gy for gx in range(lx.N) for gy in range(NY) if (gy // 2) < j0 or (gy // 2) > j1])
    yc = (j0 + j1) / (2 * r)
    def affine(c0, c1, c2):                                                 # BFS dofs of c0 + c1 (x-1/2) + c2 (y-yc)
        v = np.zeros(lx.N * NY)
        for i in range(r + 1):
            for j in range(r + 1):
                x, y = i / r, j / r
                v[(2 * i) * NY + 2 * j] = c0 + c1 * (x - 0.5) + c2 * (y - yc)
                v[(2 * i + 1) * NY + 2 * j] = c1
                v[(2 * i) * NY + 2 * j + 1] = c2
        return v
    P = np.array([affine(1, 0, 0), affine(0, 1, 0), affine(0, 0, 1)]).T if mset != 'M2' else affine(0, 0, 1)[:, None]
    ASS = A[np.ix_(S, S)]; CS = C[:, S]; k = CS.shape[0]
    K = np.block([[ASS, CS.T], [CS, np.zeros((k, k))]])
    X = np.linalg.solve(K, np.vstack([np.zeros((len(S), P.shape[1])), -C @ P]))[:len(S)]
    E = X.T @ ASS @ X; W = P.T @ MP @ P
    E = (E + E.T) / 2; W = (W + W.T) / 2
    # check: v = p + s lies in the kernel of the cell moments
    V = P.copy(); V[S, :] += X
    kern = float(np.abs(C @ V).max())
    return float(np.sqrt(sla.eigh(W, E, eigvals_only=True).max())), kern


def direct_constant(r, j0, j1, kappa, mset):
    """c_a over the whole discrete kernel, computed as in kernel_consts.py (cell moments of degree DEG, plus the
    piece moments against 1 and s for M2)."""
    Dy = np.ones(r); Dy[j0:j1] = kappa
    lx = Line(r, np.ones(r)); ly = Line(r, Dy); l1 = Line(r, np.ones(r)); d = lambda m: m.toarray()
    A = np.kron(d(lx.K2), d(ly.M)) + 2 * np.kron(d(lx.K1), d(ly.K1)) + np.kron(d(lx.M), d(ly.K2))
    MD = np.kron(d(lx.M), d(ly.M))
    y0, y1 = j0 / r, j1 / r
    rows = [np.kron(lx.load(lambda x: (x - 0.5) ** a), l1.load(lambda y: (y - 0.5) ** b))
            for a in range(4) for b in range(4) if a + b <= DEG[mset]]
    if mset == 'M2':
        rows += [np.kron(lx.load(lambda x: 1 + 0 * x), l1.load(lambda y: 1 + 0 * y, y0, y1)),
                 np.kron(lx.load(lambda x: x - 0.5), l1.load(lambda y: 1 + 0 * y, y0, y1))]
    Z = sla.null_space(np.array(rows)); Az = Z.T @ A @ Z; Az = (Az + Az.T) / 2
    return float(np.sqrt(sla.eigh(Z.T @ MD @ Z, Az, eigvals_only=True).max()))


if __name__ == '__main__':
    print('Discrete witness on one cell (H = 1), free boundary, BFS; piece rows [j0, j1)')
    print('c_a(1e6): direct computation over the discrete kernel at kappa = 10^6; lower bound 10^3 c_w')
    configs = [(16, 6, 10, 'centred, w=H/4'), (16, 2, 6, 'off-centre, w=H/4'), (16, 0, 4, 'on cell edge, w=H/4'),
               (16, 8, 16, 'upper half, w=H/2'), (8, 2, 6, 'cell of Table 1, w=H/2 centred')]
    worst = 0.0
    for (r, j0, j1, name) in configs:
        print(f'\n{name} (r = {r})')
        for mset in (['M1', 'M1Q', 'M1C', 'M2'] if r == 16 else ['M1', 'M2']):
            rk, m, ncol = exact_cell_rank(r, j0, j1, mset)
            cw, kern = witness_constant(r, j0, j1, mset)
            ca = direct_constant(r, j0, j1, 1e6, mset); rel = ca / (1e3 * cw) - 1; worst = max(worst, abs(rel))
            print(f'  {mset:4s} cell moments {m:2d}: exact rank on S_h = {rk} of {m} ({ncol} columns) '
                  f'{"FULL" if rk == m else "DEFICIENT"};  c_w = {cw:.6e}  (max |moments of v| = {kern:.1e});  '
                  f'c_a(1e6) = {ca:.6f}, 10^3 c_w = {1e3 * cw:.6f}, ratio - 1 = {rel:.2e}', flush=True)
    print(f'\nlargest |c_a(1e6) / (10^3 c_w) - 1| = {worst:.2e}')
