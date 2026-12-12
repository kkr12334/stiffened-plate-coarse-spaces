"""New lifting R = Rt + B (I - Phi Rt) for the measurement-based coarse space (stage two).

Rt = sum_T I_h(theta_T P_T): P_T = local energy minimiser on the closed 1-layer patch of T with natural
patch-boundary conditions (domain boundary stays clamped) and the patch measurements imposed;
theta_T = C^1 quadratic-B-spline partition of unity; I_h = nodal Hermite interpolation of the product.
B = cell bubbles (clamped cell boundary) with Phi_K B_K = I.
"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
from plate_t1 import Plate, patch_dofs
from lod import cell_stiffness


def B2(t):
    t = np.asarray(t, float); out = np.zeros_like(t)
    a = (t >= 0) & (t < 1); b = (t >= 1) & (t < 2); c = (t >= 2) & (t <= 3)
    out[a] = t[a]**2/2; out[b] = (-2*t[b]**2 + 6*t[b] - 3)/2; out[c] = (3-t[c])**2/2
    return out


def dB2(t):
    t = np.asarray(t, float); out = np.zeros_like(t)
    a = (t >= 0) & (t < 1); b = (t >= 1) & (t < 2); c = (t >= 2) & (t <= 3)
    out[a] = t[a]; out[b] = -2*t[b] + 3; out[c] = -(3-t[c])
    return out


def theta1d(pl):
    """th[i, ix], dth[i, ix]: 1D C^1 partition of unity and its x-derivative at fine nodes ix=0..nf."""
    nc, r, H = pl.nc, pl.r, pl.H
    s = np.arange(pl.nf+1)/r                       # x/H at nodes
    N = {k: B2(s-(k-1)) for k in range(-1, nc+1)}
    dN = {k: dB2(s-(k-1))/H for k in range(-1, nc+1)}
    th = np.array([N[i] for i in range(nc)]); dth = np.array([dN[i] for i in range(nc)])
    th[0] += N[-1]; dth[0] += dN[-1]; th[nc-1] += N[nc]; dth[nc-1] += dN[nc]
    return th, dth


def _inv(pl):
    inv = -np.ones(pl.lx.N*pl.NY, int); inv[pl.free] = np.arange(pl.n); return inv


def _block_full(pl, X0, X1, Y0, Y1):
    """full-dof indices of nodes ix in [X0,X1], iy in [Y0,Y1], shape (nxl,2,nyl,2)."""
    ix = np.arange(X0, X1+1); iy = np.arange(Y0, Y1+1)
    gx = (2*ix[:, None] + np.arange(2)[None, :])          # nxl,2
    gy = (2*iy[:, None] + np.arange(2)[None, :])          # nyl,2
    return gx[:, :, None, None]*pl.NY + gy[None, None, :, :]


def kkt_solve(Al, Pl, nrhs_unit):
    """solve [[Al,Pl^T],[Pl,0]] X = [0; I] with symmetric diagonal scaling and 2 refinement steps.
    returns X (unscaled) and the relative residual of the ORIGINAL system."""
    nd, ni = Al.shape[0], Pl.shape[0]
    d = np.abs(Al.diagonal()); d[d == 0] = 1; sd = 1/np.sqrt(d)
    Ps = Pl @ sp.diags(sd)
    rn = np.sqrt(np.asarray(Ps.multiply(Ps).sum(axis=1)).ravel()); rn[rn == 0] = 1; sm = 1/rn
    S = sp.diags(np.concatenate([sd, sm]))
    K = sp.bmat([[Al, Pl.T], [Pl, None]], format='csc')
    Ks = (S @ K @ S).tocsc()
    lk = spla.splu(Ks, permc_spec='COLAMD')
    Rhs = np.zeros((nd+ni, ni)); Rhs[nd+np.arange(ni), np.arange(ni)] = 1
    X = S @ lk.solve(S @ Rhs)
    for _ in range(2):
        X = X + S @ lk.solve(S @ (Rhs - K @ X))
    Rr = K @ X - Rhs
    res = float(np.linalg.norm(Rr)/np.linalg.norm(Rhs))
    res_s = float(np.linalg.norm(S @ Rr)/np.linalg.norm(S @ Rhs))   # residual of the scaled system
    return X, res, res_s


def build_Rt(pl, Phi, owner, AT=None):
    nc, r = pl.nc, pl.r
    own = np.array(owner); m = Phi.shape[0]
    if AT is None: AT = cell_stiffness(pl)
    inv = _inv(pl); th, dth = theta1d(pl)
    rows, cols, vals = [], [], []; maxres = 0.0; maxres_s = 0.0; nmax = 0
    for cx in range(nc):
        for cy in range(nc):
            cxs = range(max(cx-1, 0), min(cx+2, nc)); cys = range(max(cy-1, 0), min(cy+2, nc))
            X0, X1 = cxs[0]*r, (cxs[-1]+1)*r; Y0, Y1 = cys[0]*r, (cys[-1]+1)*r
            full = _block_full(pl, X0, X1, Y0, Y1); loc = inv[full]; mask = loc >= 0
            fd = loc[mask]                                   # free positions, in (ix,ax,iy,ay) order
            Al = None
            for a in cxs:
                for b in cys:
                    Ac = AT[(a, b)][fd][:, fd]
                    Al = Ac if Al is None else Al + Ac
            inp = np.where((np.abs(own[:, 0]-cx) <= 1) & (np.abs(own[:, 1]-cy) <= 1))[0]
            Pl = Phi[inp][:, fd]
            nd, ni = len(fd), len(inp); nmax = max(nmax, nd)
            X, rs, rss = kkt_solve(Al, Pl, ni); maxres = max(maxres, rs); maxres_s = max(maxres_s, rss)
            V = np.zeros(full.shape + (ni,)); V[mask] = X[:nd]
            tx, dtx = th[cx, X0:X1+1], dth[cx, X0:X1+1]; ty, dty = th[cy, Y0:Y1+1], dth[cy, Y0:Y1+1]
            t = (tx[:, None]*ty[None, :])[:, :, None]; t_x = (dtx[:, None]*ty[None, :])[:, :, None]
            t_y = (tx[:, None]*dty[None, :])[:, :, None]; t_xy = (dtx[:, None]*dty[None, :])[:, :, None]
            v00, v10, v01, v11 = V[:, 0, :, 0], V[:, 1, :, 0], V[:, 0, :, 1], V[:, 1, :, 1]
            W = np.zeros_like(V)
            W[:, 0, :, 0] = t*v00
            W[:, 1, :, 0] = t_x*v00 + t*v10
            W[:, 0, :, 1] = t_y*v00 + t*v01
            W[:, 1, :, 1] = t_xy*v00 + t_x*v01 + t_y*v10 + t*v11
            Wf = W[mask]                                     # nd x ni
            ii, jj = np.nonzero(Wf)
            rows.append(fd[ii]); cols.append(inp[jj]); vals.append(Wf[ii, jj])
    Rt = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(pl.n, m)).tocsr()
    return Rt, (float(maxres), float(maxres_s)), nmax


def build_B(pl, Phi, owner):
    own = np.array(owner); m = Phi.shape[0]
    rows, cols, vals = [], [], []; maxres = 0.0; maxres_s = 0.0
    for cx in range(pl.nc):
        for cy in range(pl.nc):
            dofs = patch_dofs(pl, cx, cy, 0)
            mine = np.where((own[:, 0] == cx) & (own[:, 1] == cy))[0]
            Pl = Phi[mine][:, dofs]
            nd, ni = len(dofs), len(mine)
            X, rs, rss = kkt_solve(pl.A[dofs][:, dofs].tocsr(), Pl, ni); maxres = max(maxres, rs); maxres_s = max(maxres_s, rss)
            Xd = X[:nd]; ii, jj = np.nonzero(Xd)
            rows.append(dofs[ii]); cols.append(mine[jj]); vals.append(Xd[ii, jj])
    B = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(pl.n, m)).tocsr()
    return B, (float(maxres), float(maxres_s))


def build_R(pl, Phi, owner, AT=None):
    """returns R, Rt, info dict."""
    Rt, resRt, nmax = build_Rt(pl, Phi, owner, AT)
    B, resB = build_B(pl, Phi, owner)
    m = Phi.shape[0]
    R = (Rt + B @ (sp.identity(m, format='csr') - Phi @ Rt)).tocsr()
    R.eliminate_zeros()
    D = (Phi @ R - sp.identity(m)).tocoo()
    err = float(np.abs(D.data).max()) if D.nnz else 0.0
    return R, Rt, {'resid_Rt_local': resRt[0], 'resid_Rt_local_scaled': resRt[1],
                   'resid_B_local': resB[0], 'resid_B_local_scaled': resB[1], 'PhiR_minus_I': err,
                   'Rt_patch_unknowns_max': int(nmax), 'nnz_R': int(R.nnz)}


def proj_norm(pl, lu, Phi, R, tol=1e-8):
    """energy operator norm of P = R Phi: sqrt(lambda_max) of P^T A P v = lambda A v."""
    n = pl.n; A = pl.A; RT = R.T.tocsr(); PhiT = Phi.T.tocsr()
    def mv(v):
        v = np.asarray(v).ravel(); w = R @ (Phi @ v); return PhiT @ (RT @ (A @ w))
    Op = spla.LinearOperator((n, n), matvec=mv, dtype=float)
    Minv = spla.LinearOperator((n, n), matvec=lambda v: lu.solve(np.asarray(v).ravel()), dtype=float)
    try:
        lam, vec = spla.eigsh(Op, k=1, M=A, Minv=Minv, which='LA', tol=tol, maxiter=3000)
        return float(np.sqrt(lam[0])), True, 'eigsh'
    except Exception as e:
        rng = np.random.default_rng(1); v = rng.standard_normal(n); lam = 0.0
        for _ in range(100):
            w = lu.solve(mv(v)); v = w/np.sqrt(w @ (A @ w))
        lam = float(v @ mv(v))/float(v @ (A @ v))
        return float(np.sqrt(lam)), False, f'power100 ({type(e).__name__})'


def energy(pl, u):
    return float(np.sqrt(u @ (pl.A @ u)))
