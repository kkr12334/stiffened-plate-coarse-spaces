"""T1 plate localization test (first stage, aligned strips).

Clamped Kirchhoff plate on (0,1)^2, nu = 0 (weighted Frobenius Hessian energy),
a(u,v) = int D (u_xx v_xx + 2 u_xy v_xy + u_yy v_yy).
Fine space: tensor cubic Hermite (Bogner-Fox-Schmit), C^1 conforming, uniform h.
D depends on y only: horizontal stiff strips spanning the whole width, aligned with the fine grid.
Coarse mesh: nc x nc squares, H = 1/nc.

Measurement sets (all unweighted L2 moments, centred and scaled, rows normalised):
  M1  : cell moments {1, x~, y~}                                   (Hou-Zhang / plain gamblet)
  M1Q : M1 + {x~^2, x~y~, y~^2} on cells that contain a strip piece  (geometry-blind, same dim as M3)
  M2  : M1 + piece moments {1, s~}
  M3  : M1 + piece moments {1, s~, n~}                              (three affine moments per piece)
Piece = strip intersected with coarse cell (a rectangle; s = x along the strip, n = y - y_centre).

Outputs:
  * verification: rank of Phi, exact reproduction of a cellwise-affine load by the ideal space (V1),
    residuals of the fine solve;
  * ideal (global) basis-function energy tails for a selected cell on a strip;
  * localized-basis Galerkin errors for patch radius ell (truncated measurement constraints,
    clamped patch boundary), for several loads; coarse dimension, patch unknowns, conditioning.
"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla, scipy.linalg as sla
import json, time, sys, argparse

GP, GW = np.polynomial.legendre.leggauss(6); GP = (GP + 1) / 2; GW = GW / 2

def shp(t, h):
    f = np.array([1-3*t**2+2*t**3, h*(t-2*t**2+t**3), 3*t**2-2*t**3, h*(-t**2+t**3)])
    d = np.array([(-6*t+6*t**2)/h, 1-4*t+3*t**2, (6*t-6*t**2)/h, -2*t+3*t**2])
    dd = np.array([(-6+12*t)/h**2, (-4+6*t)/h, (6-12*t)/h**2, (-2+6*t)/h])
    return f, d, dd

def elem1d(h):
    m = np.zeros((4, 4)); k1 = np.zeros((4, 4)); k2 = np.zeros((4, 4))
    for t, w in zip(GP, GW):
        f, d, dd = shp(t, h)
        m += w*h*np.outer(f, f); k1 += w*h*np.outer(d, d); k2 += w*h*np.outer(dd, dd)
    return m, k1, k2

class Line:
    """1D uniform cubic Hermite mesh on (0,1) with n elements and element weights wt."""
    def __init__(self, n, wt):
        self.n = n; self.h = 1.0/n; self.N = 2*(n+1)
        self.nodes = np.linspace(0, 1, n+1)
        m, k1, k2 = elem1d(self.h); self.m, self.k1, self.k2 = m, k1, k2
        rows, cols, vm, v1, v2 = [], [], [], [], []
        for e in range(n):
            idx = np.arange(2*e, 2*e+4)
            R, C = np.meshgrid(idx, idx, indexing='ij')
            rows.append(R.ravel()); cols.append(C.ravel())
            vm.append(wt[e]*m.ravel()); v1.append(wt[e]*k1.ravel()); v2.append(wt[e]*k2.ravel())
        r = np.concatenate(rows); c = np.concatenate(cols)
        mk = lambda v: sp.csr_matrix((np.concatenate(v), (r, c)), shape=(self.N, self.N))
        self.M, self.K1, self.K2 = mk(vm), mk(v1), mk(v2)

    def load(self, fun, a=0.0, b=1.0):
        """int_a^b fun(x) phi_i(x) dx; [a,b] must be a union of whole elements."""
        out = np.zeros(self.N)
        for e in range(self.n):
            x0 = self.nodes[e]
            if x0 < a - 1e-12 or x0 + self.h > b + 1e-12: continue
            for t, w in zip(GP, GW):
                f, _, _ = shp(t, self.h)
                out[2*e:2*e+4] += w*self.h*fun(x0 + t*self.h)*f
        return out

class Plate:
    def __init__(self, nf, nc, strips, kappa):
        assert nf % nc == 0
        self.nf, self.nc, self.r = nf, nc, nf // nc
        self.H = 1.0/nc; self.h = 1.0/nf
        self.strips = strips; self.kappa = kappa
        ymid = (np.arange(nf) + 0.5)/nf
        Dy = np.ones(nf)
        for (y0, y1) in strips:
            Dy[(ymid > y0) & (ymid < y1)] = kappa
        self.Dy = Dy
        self.lx = Line(nf, np.ones(nf)); self.ly = Line(nf, Dy); self.ly1 = Line(nf, np.ones(nf))
        lx, ly = self.lx, self.ly
        A = sp.kron(lx.K2, ly.M) + 2*sp.kron(lx.K1, ly.K1) + sp.kron(lx.M, ly.K2)
        self.NY = ly.N
        # clamped: drop all 4 dofs of boundary nodes
        gx = np.arange(lx.N); gy = np.arange(ly.N)
        ix = gx // 2; iy = gy // 2
        keepx = (ix >= 1) & (ix <= nf-1); keepy = (iy >= 1) & (iy <= nf-1)
        keep = np.kron(keepx, keepy).astype(bool)
        self.free = np.where(keep)[0]
        self.nodex = np.kron(ix, np.ones(ly.N, int)); self.nodey = np.kron(np.ones(lx.N, int), iy)
        self.A = A.tocsr()[self.free][:, self.free].tocsc()
        self.n = len(self.free)
        # element energy machinery
        k0a = np.kron(lx.k2, lx.m)  # placeholder shapes
        m, k1, k2 = elem1d(self.h)
        self.Kloc = np.kron(k2, m) + 2*np.kron(k1, k1) + np.kron(m, k2)
        ex, ey = np.meshgrid(np.arange(nf), np.arange(nf), indexing='ij')
        ex = ex.ravel(); ey = ey.ravel(); self.ex, self.ey = ex, ey
        locx = 2*ex[:, None] + np.arange(4)[None, :]; locy = 2*ey[:, None] + np.arange(4)[None, :]
        self.eidx = (locx[:, :, None]*self.NY + locy[:, None, :]).reshape(len(ex), 16)
        self.De = Dy[ey]

    def full(self, u):
        v = np.zeros(self.lx.N*self.NY); v[self.free] = u; return v

    def elem_energy(self, u):
        U = self.full(u)[self.eidx]
        return self.De*np.einsum('ei,ij,ej->e', U, self.Kloc, U)

    def sep_load(self, fx, fy, xa=0, xb=1, ya=0, yb=1, weighted_y=False):
        ly = self.ly1
        v = np.kron(self.lx.load(fx, xa, xb), ly.load(fy, ya, yb))
        return v[self.free]

    # ---- measurements ----
    def pieces(self):
        """list of (cell_ix, cell_iy, y0, y1) strip pieces."""
        out = []
        for (y0, y1) in self.strips:
            for cy in range(self.nc):
                a, b = cy*self.H, (cy+1)*self.H
                lo, hi = max(a, y0), min(b, y1)
                if hi - lo > 1e-12:
                    for cx in range(self.nc):
                        out.append((cx, cy, lo, hi))
        return out

    def measurements(self, mset):
        """returns Phi (m x n, csr), owner cell list, labels."""
        H = self.H; rows = []; owner = []; lab = []
        piece_cells = set((p[0], p[1]) for p in self.pieces())
        for cx in range(self.nc):
            for cy in range(self.nc):
                xa, xb, ya, yb = cx*H, (cx+1)*H, cy*H, (cy+1)*H
                xc, yc = (xa+xb)/2, (ya+yb)/2
                polys = [(lambda x: 1+0*x, lambda y: 1+0*y, 'c1'),
                         (lambda x, xc=xc: (x-xc)/H, lambda y: 1+0*y, 'cx'),
                         (lambda x: 1+0*x, lambda y, yc=yc: (y-yc)/H, 'cy')]
                if mset == 'M1Q' and (cx, cy) in piece_cells:
                    polys += [(lambda x, xc=xc: ((x-xc)/H)**2, lambda y: 1+0*y, 'cxx'),
                              (lambda x, xc=xc: (x-xc)/H, lambda y, yc=yc: (y-yc)/H, 'cxy'),
                              (lambda x: 1+0*x, lambda y, yc=yc: ((y-yc)/H)**2, 'cyy')]
                for fx, fy, l in polys:
                    v = self.sep_load(fx, fy, xa, xb, ya, yb); v[np.abs(v) < 1e-15*np.abs(v).max()] = 0; rows.append(sp.csr_matrix(v)); owner.append((cx, cy)); lab.append(l)
        if mset in ('M2', 'M3'):
            for (cx, cy, y0, y1) in self.pieces():
                xa, xb = cx*H, (cx+1)*H; xc = (xa+xb)/2; yc = (y0+y1)/2; w = y1-y0
                polys = [(lambda x: 1+0*x, lambda y: 1+0*y, 'p1'),
                         (lambda x, xc=xc: (x-xc)/H, lambda y: 1+0*y, 'ps')]
                if mset == 'M3':
                    polys.append((lambda x: 1+0*x, lambda y, yc=yc, w=w: (y-yc)/w, 'pn'))
                for fx, fy, l in polys:
                    v = self.sep_load(fx, fy, xa, xb, y0, y1); v[np.abs(v) < 1e-15*np.abs(v).max()] = 0; rows.append(sp.csr_matrix(v)); owner.append((cx, cy)); lab.append(l)
        P = sp.vstack(rows).tocsr()
        nr = np.sqrt(np.asarray(P.multiply(P).sum(axis=1)).ravel())
        P = sp.diags(1/nr) @ P
        return P.tocsr(), owner, lab

def rank_check(Phi):
    G = (Phi @ Phi.T).toarray()
    ev = np.linalg.eigvalsh(G)
    return float(ev.min()), float(ev.max()), int((ev > 1e-12*ev.max()).sum()), G.shape[0]

def patch_dofs(pl, cx, cy, ell):
    """free-dof positions (indices into pl.free ordering) of nodes strictly inside the patch."""
    x0 = max(cx-ell, 0)*pl.r; x1 = min(cx+ell+1, pl.nc)*pl.r
    y0 = max(cy-ell, 0)*pl.r; y1 = min(cy+ell+1, pl.nc)*pl.r
    nx = pl.nodex[pl.free]; ny = pl.nodey[pl.free]
    return np.where((nx > x0) & (nx < x1) & (ny > y0) & (ny < y1))[0]

def run(nf, nc, strips, kappas, msets, ells, loads_spec, sel_cell, out, local=True):
    res = {'nf': nf, 'nc': nc, 'strips': strips, 'runs': []}
    for kappa in kappas:
        t0 = time.time()
        pl = Plate(nf, nc, strips, kappa)
        lu = spla.splu(pl.A, permc_spec='COLAMD')
        loads = {name: fn(pl) for name, fn in loads_spec.items()}
        uh = {}; resid = {}
        for name, F in loads.items():
            u = lu.solve(F); uh[name] = u
            resid[name] = float(np.linalg.norm(pl.A @ u - F)/np.linalg.norm(F))
        print(f"[kappa={kappa:.0e}] n={pl.n} factor+solve {time.time()-t0:.1f}s resid={max(resid.values()):.1e}", flush=True)
        for mset in msets:
            t1 = time.time()
            Phi, owner, lab = pl.measurements(mset)
            m = Phi.shape[0]
            rk = rank_check(Phi)
            # ideal space: S = Phi A^-1 Phi^T (computed in blocks), Psi = A^-1 Phi^T S^-1
            S = np.zeros((m, m)); PhiT = Phi.T.tocsc()
            for b0 in range(0, m, 200):
                Y = lu.solve(PhiT[:, b0:b0+200].toarray())
                S[:, b0:b0+200] = Phi @ Y
            S = (S + S.T)/2
            evS = np.linalg.eigvalsh(S)
            rec = {'kappa': kappa, 'mset': mset, 'm': m, 'rank': rk, 'condS': float(evS.max()/evS.min()),
                   'fine_resid': resid}
            # ideal Galerkin errors: u_H = A^-1 Phi^T S^-1 Phi u_h
            ideal = {}
            for name, u in uh.items():
                c = sla.solve(S, Phi @ u, assume_a='pos')
                uH = lu.solve(PhiT @ c); e = u - uH
                ideal[name] = float(np.sqrt(e @ (pl.A @ e))/np.sqrt(u @ (pl.A @ u)))
            rec['ideal_err'] = ideal
            # tails of selected ideal basis functions
            cx0, cy0 = sel_cell; tails = {}
            for j, (o, l) in enumerate(zip(owner, lab)):
                if o != (cx0, cy0) or l not in ('c1', 'cy', 'p1', 'pn', 'cyy'): continue
                ej = np.zeros(m); ej[j] = 1
                psi = lu.solve(PhiT @ sla.solve(S, ej, assume_a='pos'))
                E = pl.elem_energy(psi); Et = E.sum()
                cxe = pl.ex // pl.r; cye = pl.ey // pl.r
                cheb = np.maximum(np.abs(cxe-cx0), np.abs(cye-cy0))
                along = np.abs(cxe-cx0); across = np.abs(cye-cy0)
                tails[l] = {'cheb': [float(E[cheb > k].sum()/Et) for k in range(nc)],
                            'along': [float(E[along > k].sum()/Et) for k in range(nc)],
                            'across': [float(E[across > k].sum()/Et) for k in range(nc)]}
            rec['tails'] = tails
            # localized bases
            if local:
                loc = {}
                Phi_c = Phi.tocsc()
                for ell in ells:
                    t2 = time.time(); cols = []; maxres = 0.0; nloc_max = 0
                    own_arr = np.array(owner)
                    for cx in range(nc):
                        for cy in range(nc):
                            dofs = patch_dofs(pl, cx, cy, ell)
                            inpatch = np.where((np.abs(own_arr[:, 0]-cx) <= ell) & (np.abs(own_arr[:, 1]-cy) <= ell))[0]
                            mine = np.where((own_arr[:, 0] == cx) & (own_arr[:, 1] == cy))[0]
                            Al = pl.A[dofs][:, dofs]; Pl = Phi[inpatch][:, dofs]
                            K = sp.bmat([[Al, Pl.T], [Pl, None]], format='csc')
                            nloc_max = max(nloc_max, len(dofs))
                            lk = spla.splu(K, permc_spec='COLAMD')
                            R = np.zeros((K.shape[0], len(mine)))
                            pos = {g: i for i, g in enumerate(inpatch)}
                            for k, j in enumerate(mine): R[len(dofs)+pos[j], k] = 1
                            X = lk.solve(R)
                            maxres = max(maxres, float(np.linalg.norm(K @ X - R)/np.linalg.norm(R)))
                            for k in range(len(mine)):
                                col = np.zeros(pl.n); col[dofs] = X[:len(dofs), k]; cols.append((mine[k], col))
                    cols.sort(key=lambda t: t[0])
                    Psi = np.array([c for _, c in cols]).T
                    AH = Psi.T @ (pl.A @ Psi); AH = (AH + AH.T)/2
                    evA = np.linalg.eigvalsh(AH)
                    errs = {}
                    for name, F in loads.items():
                        cH = sla.solve(AH, Psi.T @ F, assume_a='pos'); e = uh[name] - Psi @ cH
                        errs[name] = float(np.sqrt(e @ (pl.A @ e))/np.sqrt(uh[name] @ (pl.A @ uh[name])))
                    loc[ell] = {'err': errs, 'condAH': float(evA.max()/evA.min()), 'kkt_resid': maxres,
                                'patch_unknowns_max': int(nloc_max), 'time_s': round(time.time()-t2, 1)}
                    print(f"   {mset:3s} ell={ell} " + " ".join(f"{k}={v:.2e}" for k, v in errs.items()) +
                          f" condAH={loc[ell]['condAH']:.1e} kkt={maxres:.0e} ({loc[ell]['time_s']}s)", flush=True)
                rec['local'] = loc
            res['runs'].append(rec)
            tl = rec['tails'].get('c1', {}).get('along', [])
            print(f"  {mset:3s} m={m} rank={rk[2]}/{rk[3]} condS={rec['condS']:.1e} ideal=" +
                  " ".join(f"{k}={v:.1e}" for k, v in ideal.items()) +
                  f" | c1 along-tail k=1..4: " + " ".join(f"{x:.1e}" for x in tl[1:5]) +
                  f" ({time.time()-t1:.0f}s)", flush=True)
        json.dump(res, open(out, 'w'), indent=1)
    return res

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--nf', type=int, default=128); ap.add_argument('--nc', type=int, default=16)
    ap.add_argument('--kappas', default='1,1e2,1e4,1e6'); ap.add_argument('--msets', default='M1,M1Q,M2,M3')
    ap.add_argument('--ells', default='1,2,3'); ap.add_argument('--nolocal', action='store_true')
    ap.add_argument('--geom', default='w32'); ap.add_argument('--out', default='t1.json')
    a = ap.parse_args()
    if a.geom == 'w32':      # three strips, width 1/32, centred in coarse rows 4, 8, 12 of a 16-row coarse mesh
        strips = [(17/64, 19/64), (33/64, 35/64), (49/64, 51/64)]
    elif a.geom == 'w64':    # width 1/64 at the same centres
        strips = [(35/128, 37/128), (67/128, 69/128), (99/128, 101/128)]
    elif a.geom == 'small':  # for quick tests with nc=8
        strips = [(17/64, 19/64), (49/64, 51/64)]
    rng = np.random.default_rng(0)
    nc = a.nc
    coef = rng.standard_normal((nc, nc, 3))
    def affine_load(pl):
        F = np.zeros(pl.n); H = pl.H
        for cx in range(nc):
            for cy in range(nc):
                xa, ya = cx*H, cy*H; xc, yc = xa+H/2, ya+H/2; c = coef[cx, cy]
                F += c[0]*pl.sep_load(lambda x: 1+0*x, lambda y: 1+0*y, xa, xa+H, ya, ya+H)
                F += c[1]*pl.sep_load(lambda x, xc=xc: (x-xc)/H, lambda y: 1+0*y, xa, xa+H, ya, ya+H)
                F += c[2]*pl.sep_load(lambda x: 1+0*x, lambda y, yc=yc: (y-yc)/H, xa, xa+H, ya, ya+H)
        return F
    loads = {
        'V1affine': affine_load,
        'uniform': lambda pl: pl.sep_load(lambda x: 1+0*x, lambda y: 1+0*y),
        'smooth': lambda pl: pl.sep_load(lambda x: np.cos(4.3*x), lambda y: np.sin(5.1*y)+0.3),
        'patch': lambda pl: pl.sep_load(lambda x: 1+0*x, lambda y: 1+0*y, 52/128, 60/128, 77/128, 85/128),
    }
    sel = (nc//2, nc//2)
    run(a.nf, nc, strips, [float(k) for k in a.kappas.split(',')], a.msets.split(','),
        [int(e) for e in a.ells.split(',')], loads, sel, a.out, local=not a.nolocal)
