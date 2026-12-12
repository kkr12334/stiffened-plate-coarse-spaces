"""Exact-arithmetic check of the rational interpolation bounds:
C_I <= 33/8, C_{I-Ih} <= 33/8 (Hessian seminorm), C_L <= 2/15 (L2 error vs Hessian seminorm)
for bicubic Hermite interpolation of Q5 on the unit square. Written from scratch; stdlib only.
Exit status (added 9 Dec 2026): 0 only if the four positive-definiteness tests hold and the two sharpness tests
fail, as printed in the line "verdicts: ..."; 1 otherwise."""
from fractions import Fraction as Fr
from math import pi, sqrt
import json, sys
# polynomials: dict {(i,j): coeff} meaning x^i y^j
def d(p, ax):
    r = {}
    for (i, j), a in p.items():
        e = (i, j)[ax]
        if e:
            k = (i-1, j) if ax == 0 else (i, j-1)
            r[k] = r.get(k, 0) + a*e
    return r
def ev(p, x, y): return sum(a*Fr(x)**i*Fr(y)**j for (i, j), a in p.items())
def ip(p, q): return sum(a*b*Fr(1, (i+k+1)*(j+l+1)) for (i, j), a in p.items() for (k, l), b in q.items())
def lin(p, q, c):
    r = dict(p)
    for k, a in q.items(): r[k] = r.get(k, 0) + c*a
    return {k: a for k, a in r.items() if a != 0}
# 1D cubic Hermite basis on [0,1]: value/slope at 0 and 1, as coefficient lists
h1 = {('v', 0): [1, 0, -3, 2], ('s', 0): [0, 1, -2, 1], ('v', 1): [0, 0, 3, -2], ('s', 1): [0, 0, -1, 1]}
def interp(p):
    out = {}
    for (tx, nx), cx in h1.items():
        for (ty, ny), cy in h1.items():
            q = p
            if tx == 's': q = d(q, 0)
            if ty == 's': q = d(q, 1)
            val = ev(q, nx, ny)
            if val == 0: continue
            for i, a in enumerate(cx):
                for j, b in enumerate(cy):
                    if a*b: out[(i, j)] = out.get((i, j), 0) + val*a*b
    return {k: a for k, a in out.items() if a != 0}
def hess(p, q):
    return (ip(d(d(p, 0), 0), d(d(q, 0), 0)) + 2*ip(d(d(p, 0), 1), d(d(q, 0), 1)) + ip(d(d(p, 1), 1), d(d(q, 1), 1)))
mons = [{(i, j): Fr(1)} for i in range(6) for j in range(6) if i + j >= 2]   # Q5 modulo P1: 33 monomials
assert len(mons) == 33
for i in range(4):                      # sanity: interpolant reproduces Q3
    for j in range(4):
        assert interp({(i, j): Fr(1)}) == {(i, j): Fr(1)}
I = [interp(p) for p in mons]
E = [lin(p, q, Fr(-1)) for p, q in zip(mons, I)]
n = 33
S = [[hess(mons[a], mons[b]) for b in range(n)] for a in range(n)]
T = [[hess(I[a], I[b]) for b in range(n)] for a in range(n)]
Eh = [[hess(E[a], E[b]) for b in range(n)] for a in range(n)]
L = [[ip(E[a], E[b]) for b in range(n)] for a in range(n)]
def spd(A):
    A = [r[:] for r in A]; m = len(A); mn = None
    for k in range(m):
        p = A[k][k]
        if p <= 0: return False, k
        mn = p if mn is None or p < mn else mn
        for i in range(k+1, m):
            f = A[i][k]/p
            if f:
                for j in range(k+1, m): A[i][j] -= f*A[k][j]
    return True, float(mn)
def comb(c, A, B): return [[c*A[i][j] - B[i][j] for j in range(n)] for i in range(n)]
res = {}
res['S_spd'] = spd(S)
res['(33/8)^2 S - T  (C_I<=33/8)'] = spd(comb(Fr(33, 8)**2, S, T))
res['(33/8)^2 S - E  (C_{I-Ih}<=33/8)'] = spd(comb(Fr(33, 8)**2, S, Eh))
res['(2/15)^2 S - L  (C_L<=2/15)'] = spd(comb(Fr(2, 15)**2, S, L))
# sharpness: slightly smaller rationals must FAIL (numerical values 4.12186, 0.132761)
res['(412/100)^2 S - T must fail'] = spd(comb(Fr(412, 100)**2, S, T))
res['(1327/10000)^2 S - L must fail'] = spd(comb(Fr(1327, 10000)**2, S, L))
for k, v in res.items(): print(k, '->', v)
unexpected = [k for k, v in res.items() if v[0] != (not k.endswith('must fail'))]
print('verdicts:', 'all as expected (4 hold, 2 sharpness tests fail)' if not unexpected
      else 'UNEXPECTED for ' + '; '.join(unexpected))
# constants chain
Ca = 2/pi**2; Cb = sqrt(12/5)/pi
Cth = 1 + 2*sqrt(2)*Cb + sqrt(10)*Ca; Ceta = 1 + 4*Cth
print('C_a', Ca, 'C_b', Cb, 'C_theta', Cth, 'C_eta', Ceta)
out = {}
for name, dl in [('1/8', 1/8), ('1/12', 1/12)]:
    CB = dl**-6*(47.18 + 3456*dl**-2)
    CPbar = 1 + 9*Cth*(33/8) + 9*sqrt(CB)*(Ca + (2/15)*Cth/4)
    Cd = (33/8)*Ceta*(1 + 5*CPbar)
    out[name] = dict(C_B=CB, CPbar=CPbar, C_d=Cd, one_minus_theta=1/(1+Cd))
    print('delta', name, out[name])
print('glued part bound 1+9*Cth*33/8 =', 1 + 9*Cth*33/8)
sys.exit(1 if unexpected else 0)
