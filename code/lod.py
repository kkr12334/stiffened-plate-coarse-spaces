"""LOD-style localization with element (coarse-cell) correctors for the measurement-based coarse space.

Ideal space:   psi_j = (I - Q) R_j,  Q = a-orthogonal projection onto W = ker(Phi),
               R_j any coarse functions with Phi R = I (here: truncated gamblets with patch radius 1).
Element split: Q = sum_T Q_T,  a(Q_T v, w) = a_T(v, w)  for all w in W.
Localized:     Q_{T,ell} solved on the ell-layer patch of T with clamped patch boundary and with only
               the measurements supported in the patch imposed.
With ell covering the domain, psi_j equals the ideal gamblet exactly (checked in self_test).
"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla, scipy.linalg as sla
from plate_t1 import Plate, patch_dofs

def cell_stiffness(pl):
    """list over cells (cx,cy) -> sparse n x n stiffness of that cell (free dofs)."""
    inv = -np.ones(pl.lx.N*pl.NY, int); inv[pl.free] = np.arange(pl.n)
    E = pl.eidx; cxe = pl.ex // pl.r; cye = pl.ey // pl.r
    out = {}
    for cx in range(pl.nc):
        for cy in range(pl.nc):
            es = np.where((cxe == cx) & (cye == cy))[0]
            rows, cols, vals = [], [], []
            for e in es:
                loc = inv[E[e]]; ok = loc >= 0
                Ke = pl.De[e]*pl.Kloc
                Rr, Cc = np.meshgrid(loc[ok], loc[ok], indexing='ij')
                rows.append(Rr.ravel()); cols.append(Cc.ravel()); vals.append(Ke[np.ix_(ok, ok)].ravel())
            out[(cx, cy)] = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                                          shape=(pl.n, pl.n))
    return out

def truncated_gamblets(pl, Phi, owner, ell):
    own = np.array(owner); m = Phi.shape[0]
    Psi = sp.lil_matrix((pl.n, m)); maxres = 0.0
    for cx in range(pl.nc):
        for cy in range(pl.nc):
            dofs = patch_dofs(pl, cx, cy, ell)
            inp = np.where((np.abs(own[:, 0]-cx) <= ell) & (np.abs(own[:, 1]-cy) <= ell))[0]
            mine = np.where((own[:, 0] == cx) & (own[:, 1] == cy))[0]
            K = sp.bmat([[pl.A[dofs][:, dofs], Phi[inp][:, dofs].T], [Phi[inp][:, dofs], None]], format='csc')
            lk = spla.splu(K, permc_spec='COLAMD'); pos = {g: i for i, g in enumerate(inp)}
            R = np.zeros((K.shape[0], len(mine)))
            for k, j in enumerate(mine): R[len(dofs)+pos[j], k] = 1
            X = lk.solve(R); maxres = max(maxres, np.linalg.norm(K @ X - R)/np.linalg.norm(R))
            for k, j in enumerate(mine):
                Psi[dofs, j] = X[:len(dofs), k][:, None]
    return Psi.tocsc(), maxres

def lod_basis(pl, Phi, owner, ell, R, AT):
    """psi = R - sum_T Q_{T,ell} R.  R: sparse n x m with Phi R = I."""
    own = np.array(owner); m = Phi.shape[0]
    Psi = R.toarray().copy(); maxres = 0.0; nmax = 0
    Rc = R.tocsc()
    for cx in range(pl.nc):
        for cy in range(pl.nc):
            AR = AT[(cx, cy)] @ Rc                      # n x m sparse; nonzero cols = R_j touching T
            js = np.unique(AR.nonzero()[1])
            if len(js) == 0: continue
            dofs = patch_dofs(pl, cx, cy, ell); nmax = max(nmax, len(dofs))
            inp = np.where((np.abs(own[:, 0]-cx) <= ell) & (np.abs(own[:, 1]-cy) <= ell))[0]
            K = sp.bmat([[pl.A[dofs][:, dofs], Phi[inp][:, dofs].T], [Phi[inp][:, dofs], None]], format='csc')
            lk = spla.splu(K, permc_spec='COLAMD')
            B = np.zeros((K.shape[0], len(js)))
            Bfull = AR[:, js].toarray()
            # check the element load is supported inside the patch interior
            outside = np.setdiff1d(np.unique(Bfull.nonzero()[0]), dofs)
            assert len(outside) == 0 or np.abs(Bfull[outside]).max() < 1e-12*np.abs(Bfull).max(), 'load leaks out of patch'
            B[:len(dofs)] = Bfull[dofs]
            X = lk.solve(B); maxres = max(maxres, np.linalg.norm(K @ X - B)/np.linalg.norm(B))
            Psi[np.ix_(dofs, js)] -= X[:len(dofs)]
    return Psi, maxres, nmax

def self_test():
    pl = Plate(64, 8, [(17/64, 19/64)], 1e4); lu = spla.splu(pl.A)
    Phi, owner, lab = pl.measurements('M3'); m = Phi.shape[0]
    Y = lu.solve(Phi.T.toarray()); S = Phi @ Y; S = (S+S.T)/2
    Psi_ideal = Y @ np.linalg.inv(S)
    R, r0 = truncated_gamblets(pl, Phi, owner, 1)
    AT = cell_stiffness(pl)
    # cell stiffness sums to A
    print('sum A_T - A:', abs((sum(AT.values()) - pl.A)).max())
    F = pl.sep_load(lambda x: np.cos(4.3*x), lambda y: np.sin(5.1*y)+0.3); u = lu.solve(F)
    for ell in [1, 2, 3, 8]:
        Psi, res, nmax = lod_basis(pl, Phi, owner, ell, R, AT)
        AH = Psi.T @ (pl.A @ Psi); c = sla.solve(AH, Psi.T @ F); e = u - Psi @ c
        d = Psi - Psi_ideal
        print(ell, 'Galerkin err', np.sqrt(e @ (pl.A @ e))/np.sqrt(u @ (pl.A @ u)),
              'max col energy diff', max(np.sqrt(d[:, j] @ (pl.A @ d[:, j]))/np.sqrt(Psi_ideal[:, j] @ (pl.A @ Psi_ideal[:, j])) for j in range(m)),
              'Phi Psi - I', np.abs(Phi @ Psi - np.eye(m)).max(), 'res', res)

if __name__ == '__main__':
    self_test()
