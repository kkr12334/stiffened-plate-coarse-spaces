"""Exact reference constants for the Lemma 2/3 proof file (sympy, rational arithmetic)."""
import sympy as sp, itertools, json
x, y = sp.symbols('x y')

# ---- 1D cubic Hermite on [0,1]: dofs v(0), v'(0), v(1), v'(1)
h = [1-3*x**2+2*x**3, x-2*x**2+x**3, 3*x**2-2*x**3, -x**2+x**3]
def herm2d(p):
    """bicubic Hermite interpolant on (0,1)^2 of polynomial p(x,y)."""
    out = 0
    for (cx, ix) in ((0, 0), (1, 2)):
        for (cy, iy) in ((0, 0), (1, 2)):
            for ax in (0, 1):
                for ay in (0, 1):
                    d = p
                    if ax: d = sp.diff(d, x)
                    if ay: d = sp.diff(d, y)
                    val = d.subs({x: cx, y: cy})
                    out += val*h[ix+ax]*h[iy+ay].subs(x, y)
    return sp.expand(out)

def hess_form(p, q):
    f = sp.diff(p, x, 2)*sp.diff(q, x, 2)+2*sp.diff(p, x, y)*sp.diff(q, x, y)+sp.diff(p, y, 2)*sp.diff(q, y, 2)
    return sp.integrate(sp.integrate(f, (x, 0, 1)), (y, 0, 1))
def l2_form(p, q):
    return sp.integrate(sp.integrate(p*q, (x, 0, 1)), (y, 0, 1))

mons = [x**i*y**j for i in range(6) for j in range(6)]          # Q5, 36
nonaff = [m for m in mons if m not in (sp.Integer(1), x, y)]     # 33, complement of P1
Im = [herm2d(m) for m in nonaff]
# check: I reproduces Q3
assert all(sp.expand(herm2d(x**i*y**j)-x**i*y**j) == 0 for i in range(4) for j in range(4))
n = len(nonaff)
S = sp.Matrix(n, n, lambda i, j: hess_form(nonaff[i], nonaff[j]))        # |p|_2^2 on Q5/P1
T = sp.Matrix(n, n, lambda i, j: hess_form(Im[i], Im[j]))                # |I p|_2^2
E = sp.Matrix(n, n, lambda i, j: hess_form(nonaff[i]-Im[i], nonaff[j]-Im[j]))   # |p - Ip|_2^2
L = sp.Matrix(n, n, lambda i, j: l2_form(nonaff[i]-Im[i], nonaff[j]-Im[j]))     # ||p - Ip||_0^2
import numpy as np, scipy.linalg as sl, mpmath as mp
mp.mp.dps = 60
def gen_max(Tm, Sm):
    Sm_ = mp.matrix(Sm.tolist()); Tm_ = mp.matrix(Tm.tolist())
    Lc = mp.cholesky(Sm_); Li = mp.inverse(Lc)
    M = Li*Tm_*Li.T
    ev = mp.eigsy(M, eigvals_only=True)
    return max(ev)
res = {}
res['rank_S'] = S.rank()
res['C_I'] = float(mp.sqrt(gen_max(T, S)))
res['C_I_minus'] = float(mp.sqrt(gen_max(E, S)))     # |p - Ip|_2 <= C |p|_2
res['C_L'] = float(mp.sqrt(gen_max(L, S)))           # ||p - Ip||_0 <= C_L |p|_2 (unit square)

# ---- discrete bump constants: Hermite functions of a mesh of spacing 1 at node 0 on (-1,1)^2
t = sp.symbols('t')
def I1(f, g):   # integral over (-1,1) of even/odd symmetric pieces defined on t>=0 via |t|
    return sp.integrate(f*g, (t, 0, 1))
phi0 = (1-t)**2*(1+2*t); phi1 = t*(1-t)**2          # on [0,1]; phi0 even, phi1 odd extension
m00 = 2*sp.integrate(phi0, (t, 0, 1)); m11 = 2*sp.integrate(phi1*t, (t, 0, 1))
def e(f, k): return 2*sp.integrate(sp.diff(f, t, k)**2, (t, 0, 1))
res['G_diag'] = [str(m00*m00), str(m11*m00), str(m00*m11)]
E1 = e(phi0, 2)*e(phi0, 0)*2 + 2*e(phi0, 1)**2
E2 = e(phi1, 2)*e(phi0, 0) + 2*e(phi1, 1)*e(phi0, 1) + e(phi1, 0)*e(phi0, 2)
res['E_diag'] = [str(E1), str(E2), str(E2)]
res['E1_over_G1sq'] = float(E1/(m00*m00)**2); res['E2_over_G2sq'] = float(E2/(m11*m00)**2)
# ---- Lemma 1 constants
res['C_a'] = float(2/sp.pi**2); res['C_b'] = float(sp.sqrt(sp.Rational(12, 5))/sp.pi)
res['C_theta'] = float(1+2*sp.sqrt(2)*sp.sqrt(sp.Rational(12, 5))/sp.pi+sp.sqrt(10)*2/sp.pi**2)
# gradient-mean constant check: ||b-bbar||^2/(int b)^2 * area = 1/5
Lr, w = sp.symbols('L w', positive=True)
b = x*(Lr-x)/2; bb = sp.integrate(b, (x, 0, Lr))/Lr
res['mean_grad_const_sq'] = str(sp.simplify(w*sp.integrate((b-bb)**2, (x, 0, Lr))*(Lr*w)/(w*sp.integrate(b, (x, 0, Lr)))**2))
json.dump(res, open('consts.json', 'w'), indent=1); print(json.dumps(res, indent=1))
