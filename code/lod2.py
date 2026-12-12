"""Copy of lod.lod_basis using the scaled KKT solve (solvers.kkt_solve_general) for the corrector problems,
plus a truncated-gamblet routine with the same solver.  A optional (default pl.A) for the patch matrices."""
import numpy as np, scipy.sparse as sp
from plate_t1 import patch_dofs
from solvers import kkt_solve_general


def lod_basis(pl, Phi, owner, ell, R, AT, A=None):
    """psi = R - sum_T Q_{T,ell} R.  R: sparse n x m with Phi R = I.  returns Psi (dense), max raw resid, nmax, max scaled resid."""
    if A is None: A = pl.A
    A = A.tocsr(); Phi = Phi.tocsr()
    own = np.array(owner); m = Phi.shape[0]
    Psi = R.toarray(); maxres = 0.0; maxres_s = 0.0; nmax = 0
    Rc = R.tocsc()
    for cx in range(pl.nc):
        for cy in range(pl.nc):
            AR = AT[(cx, cy)] @ Rc
            js = np.unique(AR.nonzero()[1])
            if len(js) == 0: continue
            dofs = patch_dofs(pl, cx, cy, ell); nmax = max(nmax, len(dofs))
            inp = np.where((np.abs(own[:, 0]-cx) <= ell) & (np.abs(own[:, 1]-cy) <= ell))[0]
            Bfull = AR[:, js].toarray()
            outside = np.setdiff1d(np.unique(Bfull.nonzero()[0]), dofs)
            assert len(outside) == 0 or np.abs(Bfull[outside]).max() < 1e-12*np.abs(Bfull).max(), 'load leaks out of patch'
            B = np.zeros((len(dofs)+len(inp), len(js))); B[:len(dofs)] = Bfull[dofs]
            X, rs, rss = kkt_solve_general(A[dofs][:, dofs], Phi[inp][:, dofs], B)
            maxres = max(maxres, rs); maxres_s = max(maxres_s, rss)
            Psi[np.ix_(dofs, js)] -= X
    return Psi, maxres, nmax, maxres_s


def truncated_gamblets(pl, Phi, owner, ell, A=None):
    """energy-minimising functions on the clamped ell-layer patch with patch measurements imposed (unit moment
    for own measurements); scaled KKT.  returns sparse Psi (n x m), max raw resid, max scaled resid, nmax."""
    if A is None: A = pl.A
    A = A.tocsr(); Phi = Phi.tocsr()
    own = np.array(owner); m = Phi.shape[0]
    rows, cols, vals = [], [], []; maxres = 0.0; maxres_s = 0.0; nmax = 0
    for cx in range(pl.nc):
        for cy in range(pl.nc):
            dofs = patch_dofs(pl, cx, cy, ell); nmax = max(nmax, len(dofs))
            inp = np.where((np.abs(own[:, 0]-cx) <= ell) & (np.abs(own[:, 1]-cy) <= ell))[0]
            mine = np.where((own[:, 0] == cx) & (own[:, 1] == cy))[0]
            pos = {g: i for i, g in enumerate(inp)}
            Rhs = np.zeros((len(dofs)+len(inp), len(mine)))
            for k, j in enumerate(mine): Rhs[len(dofs)+pos[j], k] = 1
            X, rs, rss = kkt_solve_general(A[dofs][:, dofs], Phi[inp][:, dofs], Rhs)
            maxres = max(maxres, rs); maxres_s = max(maxres_s, rss)
            ii, kk = np.nonzero(X)
            rows.append(dofs[ii]); cols.append(mine[kk]); vals.append(X[ii, kk])
    Psi = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(pl.n, m)).tocsc()
    return Psi, float(maxres), float(maxres_s), int(nmax)
