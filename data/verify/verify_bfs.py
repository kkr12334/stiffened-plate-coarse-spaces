"""Code verification of the BFS fine solver (homogeneous clamped plate, D = 1, nu = 0).
(1) uniform load q = 1: centre deflection vs series value 1.26532e-3 (Taylor & Govindjee 2004; TW 0.00126).
(2) manufactured u = sin^2(pi x) sin^2(pi y): energy error |u-u_h|_a = sqrt(a(u,u) - (f,u_h)), a(u,u) = 2 pi^4.
"""
import sys, numpy as np, scipy.sparse.linalg as spla
sys.path.insert(0, sys.argv[1])
from plate_t1 import Plate
pi = np.pi
g   = lambda x: np.sin(pi*x)**2
g2  = lambda x: 2*pi**2*np.cos(2*pi*x)
g4  = lambda x: -8*pi**4*np.cos(2*pi*x)
one = lambda x: np.ones_like(x)
prev = None
for nf in (8, 16, 32, 64, 128):
    pl = Plate(nf, 2, [], 1.0)
    lu = spla.splu(pl.A)
    u1 = lu.solve(pl.sep_load(one, one))
    U = pl.full(u1); c = 2*(nf//2)
    wc = U[c*pl.NY + c]
    f = pl.sep_load(g4, g) + 2*pl.sep_load(g2, g2) + pl.sep_load(g, g4)
    uh = lu.solve(f)
    e = np.sqrt(max(2*pi**4 - f @ uh, 0.0))
    rate = '' if prev is None else f'  rate {np.log2(prev/e):.2f}'
    print(f'nf={nf:4d}  w_c={wc:.8e}  rel.dev={(wc-1.26532e-3)/1.26532e-3:+.2e}   |u-u_h|_a/|u|_a={e/np.sqrt(2*pi**4):.3e}{rate}')
    prev = e
