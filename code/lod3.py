"""Memory-lean LOD basis: same mathematics as lod2.lod_basis (scaled KKT correctors), but each column of Psi is
accumulated in a dense array over its support box only (owner cell +- (rad) cells, full-dof indexing), then
converted to CSC.  rad = 2 + ell (R has radius 2, correctors add ell).  No dense n x m array is formed."""
import numpy as np, scipy.sparse as sp
from plate_t1 import patch_dofs
from solvers import kkt_solve_general


def lod_basis_lean(pl, Phi, owner, ell, R, AT, A=None, rad_R=2):
    if A is None: A = pl.A
    A = A.tocsr(); Phi = Phi.tocsr()
    own = np.array(owner); m = Phi.shape[0]; nc, r, NY = pl.nc, pl.r, pl.NY
    rad = rad_R + ell
    full = pl.free; gxf = full // NY; gyf = full % NY          # full-dof coordinates of free dofs
    boxes = []                                                  # per column: (gx0, gy0, array)
    for j in range(m):
        ox, oy = own[j]
        bx0, bx1 = max(ox-rad, 0), min(ox+rad, nc-1); by0, by1 = max(oy-rad, 0), min(oy+rad, nc-1)
        gx0, gx1 = 2*bx0*r, 2*(bx1+1)*r+1; gy0, gy1 = 2*by0*r, 2*(by1+1)*r+1
        boxes.append([gx0, gy0, np.zeros((gx1-gx0+1, gy1-gy0+1))])
    Rc = R.tocsc()
    for j in range(m):                                          # Psi := R
        s, e = Rc.indptr[j], Rc.indptr[j+1]; idx = Rc.indices[s:e]
        gx0, gy0, B = boxes[j]
        B[gxf[idx]-gx0, gyf[idx]-gy0] += Rc.data[s:e]
    maxres = 0.0; maxres_s = 0.0; nmax = 0
    for cx in range(nc):
        for cy in range(nc):
            AR = AT[(cx, cy)] @ Rc
            js = np.unique(AR.nonzero()[1])
            if len(js) == 0: continue
            dofs = patch_dofs(pl, cx, cy, ell); nmax = max(nmax, len(dofs))
            inp = np.where((np.abs(own[:, 0]-cx) <= ell) & (np.abs(own[:, 1]-cy) <= ell))[0]
            Bfull = AR[:, js].toarray()
            outside = np.setdiff1d(np.unique(Bfull.nonzero()[0]), dofs)
            assert len(outside) == 0 or np.abs(Bfull[outside]).max() < 1e-12*np.abs(Bfull).max(), 'load leaks out of patch'
            Rhs = np.zeros((len(dofs)+len(inp), len(js))); Rhs[:len(dofs)] = Bfull[dofs]; del Bfull, AR
            X, rs, rss = kkt_solve_general(A[dofs][:, dofs], Phi[inp][:, dofs], Rhs)
            maxres = max(maxres, rs); maxres_s = max(maxres_s, rss)
            gx = gxf[dofs]; gy = gyf[dofs]
            for k, j in enumerate(js):
                gx0, gy0, B = boxes[j]
                ii = gx-gx0; jj = gy-gy0
                assert ii.min() >= 0 and jj.min() >= 0 and ii.max() < B.shape[0] and jj.max() < B.shape[1], 'patch outside box'
                B[ii, jj] -= X[:, k]
            del X, Rhs
    inv = -np.ones(pl.lx.N*NY, np.int64); inv[full] = np.arange(pl.n)
    indptr = np.zeros(m+1, np.int64); ind_chunks = []; dat_chunks = []
    for j in range(m):
        gx0, gy0, B = boxes[j]
        ii, jj = np.nonzero(B)
        loc = inv[(ii+gx0)*NY + (jj+gy0)]
        assert (loc >= 0).all(), 'nonzero on a clamped dof'
        o = np.argsort(loc)
        ind_chunks.append(loc[o].astype(np.int32)); dat_chunks.append(B[ii, jj][o])
        indptr[j+1] = indptr[j] + len(loc)
        boxes[j] = None
    Psi = sp.csc_matrix((np.concatenate(dat_chunks), np.concatenate(ind_chunks), indptr), shape=(pl.n, m))
    return Psi, maxres, nmax, maxres_s
