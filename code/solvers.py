"""Scaled direct solvers with iterative refinement."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla


class GlobalSolve:
    """symmetric diagonal scaling 1/sqrt(diag A), splu of the scaled matrix, 2 refinement steps on the original system."""
    def __init__(self, A, nref=2):
        self.A = A.tocsc(); self.nref = nref
        d = np.abs(self.A.diagonal()); d[d == 0] = 1; self.s = 1/np.sqrt(d)
        Ds = sp.diags(self.s)
        self.lu = spla.splu((Ds @ self.A @ Ds).tocsc(), permc_spec='COLAMD')
        self.last_resid = None

    def _raw(self, F):
        s = self.s if F.ndim == 1 else self.s[:, None]
        return s*self.lu.solve(s*F)

    def solve(self, F):
        F = np.asarray(F, float)
        X = self._raw(F)
        for _ in range(self.nref):
            X = X + self._raw(F - self.A @ X)
        nF = np.linalg.norm(F)
        self.last_resid = float(np.linalg.norm(F - self.A @ X)/nF) if nF > 0 else 0.0
        return X


def kkt_solve_general(Al, Pl, Rhs, nref=2):
    """solve [[Al, Pl^T],[Pl, 0]] X = Rhs (general rhs, vector or matrix) with the scaling of lift2.kkt_solve
    (dof block 1/sqrt(diag Al), multiplier rows normalised) and nref refinement steps.
    returns (dof part of X, relative residual of the original system, relative residual of the scaled system)."""
    Al = sp.csr_matrix(Al); Pl = sp.csr_matrix(Pl)
    nd, ni = Al.shape[0], Pl.shape[0]
    d = np.abs(Al.diagonal()); d[d == 0] = 1; sd = 1/np.sqrt(d)
    Ps = Pl @ sp.diags(sd)
    rn = np.sqrt(np.asarray(Ps.multiply(Ps).sum(axis=1)).ravel()); rn[rn == 0] = 1; sm = 1/rn
    s = np.concatenate([sd, sm]); S = sp.diags(s)
    K = sp.bmat([[Al, Pl.T], [Pl, None]], format='csc')
    lk = spla.splu((S @ K @ S).tocsc(), permc_spec='COLAMD')
    Rhs = np.asarray(Rhs, float); sc = s if Rhs.ndim == 1 else s[:, None]
    X = sc*lk.solve(sc*Rhs)
    for _ in range(nref):
        X = X + sc*lk.solve(sc*(Rhs - K @ X))
    Rr = K @ X - Rhs
    nR = np.linalg.norm(Rhs)
    res = float(np.linalg.norm(Rr)/nR) if nR > 0 else 0.0
    res_s = float(np.linalg.norm(sc*Rr)/np.linalg.norm(sc*Rhs)) if nR > 0 else 0.0
    return X[:nd], res, res_s
