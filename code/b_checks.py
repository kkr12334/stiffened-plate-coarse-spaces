"""Part B checks. usage: python3 b_checks.py B123 KAPPA OUT.json   |   python3 b_checks.py B4 OUT.json"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla, scipy.linalg as sla, json, time, sys, copy
from plate_t1 import Plate
import lod
import lod2
from lift2 import build_R, build_Rt, build_B, proj_norm
from solvers import GlobalSolve
from t3_lod import make_loads, GEOM

SMALL = [(17/64, 19/64), (49/64, 51/64)]


def en(A, v): return float(np.sqrt(v @ (A @ v)))


def colerr(A, P, Q):
    """max over columns of ||P_j - Q_j||_A / ||Q_j||_A"""
    out = 0.0
    for j in range(P.shape[1]):
        d = P[:, j]-Q[:, j]; out = max(out, en(A, d)/en(A, Q[:, j]))
    return out


def b123(kappa, out):
    pl = Plate(64, 8, SMALL, kappa); loads = make_loads(pl)
    AT = lod.cell_stiffness(pl); Asum = sum(AT.values()).tocsc()
    res = {'config': {'nf': 64, 'nc': 8, 'strips': SMALL, 'kappa': kappa}, 'B1': {}, 'B2': {}, 'B3': {}}
    res['sumAT_minus_A_rel'] = float(abs(Asum - pl.A).max()/abs(pl.A).max())
    lu_old = spla.splu(pl.A, permc_spec='COLAMD'); gs = GlobalSolve(pl.A)
    for mset in ['M3', 'M1', 'M1Q', 'M2']:
        Phi, owner, lab = pl.measurements(mset); m = Phi.shape[0]; PhiT = Phi.T.tocsc()
        # (i) old: unscaled splu, inv(S)
        Yo = lu_old.solve(PhiT.toarray()); So = Phi @ Yo; So = (So+So.T)/2; Sinv = np.linalg.inv(So)
        # (ii) GlobalSolve + Cholesky
        Yn = gs.solve(PhiT.toarray()); Sn = Phi @ Yn; Sn = (Sn+Sn.T)/2; cS = sla.cho_factor(Sn)
        r1 = {}
        for k in ['uniform', 'V1affine']:
            F = loads[k]
            uo = lu_old.solve(F); ui_o = lu_old.solve(PhiT @ (Sinv @ (Phi @ uo)))
            un = gs.solve(F); ui_n = gs.solve(PhiT @ sla.cho_solve(cS, Phi @ un))
            r1[k] = {'old_splu_invS': en(pl.A, uo-ui_o)/en(pl.A, uo), 'GlobalSolve_chol': en(pl.A, un-ui_n)/en(pl.A, un)}
        r1['condS'] = float(np.linalg.cond(Sn))
        res['B1'][mset] = r1
        print(kappa, mset, 'B1', r1, flush=True)
        if mset != 'M3': continue
        # B3: ideal basis inv(S) vs Cholesky
        P_old = Yo @ Sinv; P_new = Yn @ sla.cho_solve(cS, np.eye(m)); P_mix = Yn @ np.linalg.inv(Sn)
        res['B3'] = {'old(splu,invS)_vs_new(GlobalSolve,chol)': colerr(pl.A, P_old, P_new),
                     'same_Y(GlobalSolve)_invS_vs_chol': colerr(pl.A, P_mix, P_new),
                     'max_abs_entry_rel_old_vs_new': float(np.abs(P_old-P_new).max()/np.abs(P_new).max())}
        print(kappa, 'B3', res['B3'], flush=True)
        # B2
        R, Rt, info = build_R(pl, Phi, owner, AT); res['R_info'] = info
        Qo, _ = np.linalg.qr(PhiT.toarray())
        for Aname, Av in [('pl.A', pl.A), ('sumAT', Asum)]:
            g2 = gs if Aname == 'pl.A' else GlobalSolve(Av)
            Y = g2.solve(PhiT.toarray()); S = Phi @ Y; S = (S+S.T)/2
            Pid = Y @ sla.cho_solve(sla.cho_factor(S), np.eye(m))
            for meth in ['lod.lod_basis(old)', 'lod2']:
                t0 = time.time()
                if meth == 'lod2':
                    Psi, kres, nmax, kres_s = lod2.lod_basis(pl, Phi, owner, pl.nc, R, AT, A=Av)
                else:
                    pl2 = copy.copy(pl); pl2.A = Av.tocsc()
                    Psi, kres, nmax = lod.lod_basis(pl2, Phi, owner, pl.nc, R, AT); kres_s = None
                AP = Av @ Psi; AP = np.asarray(AP)
                rr = AP - Qo @ (Qo.T @ AP)
                sub = float(max(np.linalg.norm(rr[:, j])/np.linalg.norm(AP[:, j]) for j in range(m)))
                AP2 = Av @ Pid; rr2 = AP2 - Qo @ (Qo.T @ AP2)
                sub_id = float(max(np.linalg.norm(rr2[:, j])/np.linalg.norm(AP2[:, j]) for j in range(m)))
                rec = {'max_col_energy_err_vs_ideal': colerr(Av, Psi, Pid),
                       'PhiPsi_minus_I': float(np.abs(Phi @ Psi - np.eye(m)).max()),
                       'subspace_resid_LOD': sub, 'subspace_resid_ideal': sub_id,
                       'PhiPsiideal_minus_I': float(np.abs(Phi @ Pid - np.eye(m)).max()),
                       'kkt_resid': float(kres), 'kkt_resid_scaled': kres_s, 'time_s': round(time.time()-t0, 1)}
                res['B2'][f'{meth}|A={Aname}'] = rec
                print(kappa, 'B2', meth, Aname, rec, flush=True)
                json.dump(res, open(out, 'w'), indent=1)
        json.dump(res, open(out, 'w'), indent=1)
    json.dump(res, open(out, 'w'), indent=1)


def dense_norm(A, Rop, Phi, gs):
    m = Phi.shape[0]; PhiT = Phi.T.tocsc()
    S = np.zeros((m, m))
    for b0 in range(0, m, 64): S[:, b0:b0+64] = Phi @ gs.solve(PhiT[:, b0:b0+64].toarray())
    S = (S+S.T)/2; L = np.linalg.cholesky(S)
    G = (Rop.T @ (A @ Rop)); G = G.toarray() if sp.issparse(G) else G; G = (G+G.T)/2
    lam = np.linalg.eigvalsh(L.T @ G @ L)
    return float(np.sqrt(lam.max()))


def b4(out):
    res = {}
    # (small case) kappa 1e4, M3 and M1
    pl = Plate(64, 8, SMALL, 1e4); AT = lod.cell_stiffness(pl); gs = GlobalSolve(pl.A); lu = spla.splu(pl.A, permc_spec='COLAMD')
    for mset in ['M3', 'M1']:
        Phi, owner, lab = pl.measurements(mset); R, Rt, info = build_R(pl, Phi, owner, AT)
        N1, conv, how = proj_norm(pl, lu, Phi, R)
        # eigenpair residual: rerun eigsh to get vector (same settings as lift2.proj_norm)
        A = pl.A; RT = R.T.tocsr(); PhiT = Phi.T.tocsr(); n = pl.n
        mv = lambda v: PhiT @ (RT @ (A @ (R @ (Phi @ np.asarray(v).ravel()))))
        Op = spla.LinearOperator((n, n), matvec=mv, dtype=float)
        Minv = spla.LinearOperator((n, n), matvec=lambda v: lu.solve(np.asarray(v).ravel()), dtype=float)
        lam, vec = spla.eigsh(Op, k=1, M=A, Minv=Minv, which='LA', tol=1e-8, maxiter=3000)
        v = vec[:, 0]; l = lam[0]
        resid = float(np.linalg.norm(mv(v) - l*(A @ v))/np.linalg.norm(l*(A @ v)))
        rq = float((v @ mv(v))/(v @ (A @ v)))
        N2 = dense_norm(A, R, Phi, gs)
        res[f'small_k1e4_{mset}'] = {'proj_norm': N1, 'proj_conv': conv, 'eig_resid': resid, 'rayleigh_sqrt': float(np.sqrt(rq)),
                                     'lambda_eigsh': float(l), 'dense_norm': N2}
        print(mset, res[f'small_k1e4_{mset}'], flush=True)
        json.dump(res, open(out, 'w'), indent=1)
    # nf=128, nc=16, w32, M3, kappa 1 and 1e2: R, X = B(I - Phi Rt), Rt
    for kappa in [1.0, 1e2]:
        pl = Plate(128, 16, GEOM['w32'], kappa); AT = lod.cell_stiffness(pl); gs = GlobalSolve(pl.A)
        Phi, owner, lab = pl.measurements('M3'); m = Phi.shape[0]
        Rt, _, _ = build_Rt(pl, Phi, owner, AT); B, _ = build_B(pl, Phi, owner)
        X = (B @ (sp.identity(m, format='csr') - Phi @ Rt)).tocsr(); R = (Rt + X).tocsr()
        rec = {'R': dense_norm(pl.A, R, Phi, gs), 'X=B(I-Phi Rt)': dense_norm(pl.A, X, Phi, gs), 'Rt': dense_norm(pl.A, Rt, Phi, gs),
               'B_alone(B Phi)': dense_norm(pl.A, B, Phi, gs)}
        res[f'nf128_nc16_w32_M3_k{kappa:.0e}'] = rec
        print(kappa, rec, flush=True)
        json.dump(res, open(out, 'w'), indent=1)


if __name__ == '__main__':
    if sys.argv[1] == 'B123': b123(float(sys.argv[2]), sys.argv[3])
    else: b4(sys.argv[2])
