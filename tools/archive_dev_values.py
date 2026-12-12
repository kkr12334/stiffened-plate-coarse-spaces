"""Records for the appendix values that so far had none (11 Dec 2026). Uses the solver files in ../code unchanged.

  liftnorm NC MSET OUT.json   Table 14: energy norm ||R Phi||_a of the lifting of Section 4 for kappa = 1, 1e2, 1e4,
                              1e6 at h = 1/128, strips w32, coarse mesh 1/NC; for M3 also the glued part ||Rt Phi||_a.
                              Same computation as code/b_checks.py (dense_norm), which produced data/json/B4.json for
                              M3, H = 1/16, kappa <= 1e2.
  oldlift OUT.json            Table 19, middle column: element correctors (radius l = 3, 4) on the preliminary lifting
                              by truncated constrained minimizers of radius one (code/lod.py: truncated_gamblets,
                              lod_basis), M3, kappa = 1e4, H = 1/16, h = 1/128, w32; relative energy errors as in
                              code/t3_lod.py (evaluate). Also ||R_old Phi u_h||_a / ||u_h||_a for the uniform and smooth
                              loads at H = 1/8, 1/16, 1/32.
  oldratio OUT.json           The ratio ||R_old Phi u_h||_a / ||u_h||_a in the setting where it was first measured on
                              14 Nov 2026 (the stage-1 script lift_check.py, not released): M1, kappa = 1, one strip
                              [33/64, 35/64], fine solve by scipy splu, at (h, H) = (1/64, 1/8) and (1/128, 1/16), the
                              source of the values 21, 16 and 86, 65 of the first draft; also (1/128, 1/8), (1/128, 1/32).
Each record stores the SHA-256 of the solver files it imports.
Run from the repository root:  python tools/archive_dev_values.py liftnorm 16 M1 data/json/LIFTNORM_16_M1.json
"""
import os, sys, json, time, hashlib
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(k, '4')
import numpy as np, scipy.sparse as sp, scipy.linalg as sla

CODE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
sys.path.insert(0, CODE)
if os.name == 'nt':   # t3_lod.py imports the Unix-only module resource (used only by its main); as tools/run_t3_win.py
    import types
    sys.modules.setdefault('resource', types.ModuleType('resource'))
from plate_t1 import Plate  # noqa: E402
import lod  # noqa: E402
from lift2 import build_Rt, build_B  # noqa: E402
from solvers import GlobalSolve  # noqa: E402
from b_checks import dense_norm  # noqa: E402
from t3_lod import make_loads, evaluate, GEOM  # noqa: E402

SRC = ('plate_t1.py', 'lod.py', 'lift2.py', 'solvers.py', 'b_checks.py', 't3_lod.py')
KAPPAS = (1.0, 1e2, 1e4, 1e6)


def sha():
    return {f: hashlib.sha256(open(os.path.join(CODE, f), 'rb').read()).hexdigest() for f in SRC}


def save(res, out):
    json.dump(res, open(out, 'w'), indent=1)


def liftnorm(nc, mset, out):
    res = {'config': {'nf': 128, 'nc': nc, 'geom': 'w32', 'mset': mset, 'kappas': list(KAPPAS),
                      'quantity': 'sqrt of the largest eigenvalue of (R Phi)^T A (R Phi) w.r.t. A (b_checks.dense_norm)',
                      'code_sha256': sha()}, 'runs': {}}
    for kappa in KAPPAS:
        t0 = time.time()
        pl = Plate(128, nc, GEOM['w32'], kappa); AT = lod.cell_stiffness(pl); gs = GlobalSolve(pl.A)
        Phi, owner, lab = pl.measurements(mset); m = Phi.shape[0]
        Rt, rtres, _ = build_Rt(pl, Phi, owner, AT); B, bres = build_B(pl, Phi, owner)
        R = (Rt + B @ (sp.identity(m, format='csr') - Phi @ Rt)).tocsr()
        PR = Phi @ R; PR = PR.toarray() if sp.issparse(PR) else PR
        rec = {'m': int(m), 'n': int(pl.n), 'R': dense_norm(pl.A, R, Phi, gs),
               'PhiR_minus_I': float(np.abs(PR - np.eye(m)).max()), 'resid_Rt': rtres, 'resid_B': bres}
        if mset == 'M3':
            rec['Rt'] = dense_norm(pl.A, Rt, Phi, gs)
        rec['time_s'] = round(time.time() - t0, 1)
        res['runs'][f'{kappa:.0e}'] = rec; save(res, out)
        print(f'H=1/{nc} {mset} kappa={kappa:.0e}: ' + ' '.join(f'{k}={v}' for k, v in rec.items()), flush=True)
        del pl, AT, gs, Rt, B, R


def oldlift(out):
    res = {'config': {'nf': 128, 'geom': 'w32', 'mset': 'M3', 'kappa': 1e4,
                      'lifting': 'lod.truncated_gamblets(radius 1)', 'basis': 'lod.lod_basis (element correctors)',
                      'code_sha256': sha()}, 'runs': {}, 'ratio_RPhi_u': {}}
    for nc in (16, 8, 32):
        t0 = time.time()
        pl = Plate(128, nc, GEOM['w32'], 1e4); AT = lod.cell_stiffness(pl); gs = GlobalSolve(pl.A)
        loads = make_loads(pl)
        uh = {k: gs.solve(F) for k, F in loads.items()}
        en = lambda v: float(np.sqrt(v @ (pl.A @ v)))
        nrm = {k: en(u) for k, u in uh.items()}
        Phi, owner, lab = pl.measurements('M3')
        R0, r0res = lod.truncated_gamblets(pl, Phi, owner, 1)
        res['ratio_RPhi_u'][f'H=1/{nc}'] = {k: en(np.asarray(R0 @ (Phi @ uh[k])).ravel()) / nrm[k]
                                             for k in ('uniform', 'smooth')}
        print(f'H=1/{nc}: ||R_old Phi u||/||u|| =', res['ratio_RPhi_u'][f'H=1/{nc}'], flush=True)
        if nc == 16:
            m = Phi.shape[0]; PhiT = Phi.T.tocsc(); S = np.zeros((m, m))
            for b0 in range(0, m, 64):
                S[:, b0:b0 + 64] = Phi @ gs.solve(PhiT[:, b0:b0 + 64].toarray())
            S = (S + S.T) / 2; cS = sla.cho_factor(S)
            uid = {k: gs.solve(PhiT @ sla.cho_solve(cS, Phi @ u)) for k, u in uh.items()}
            for ell in (3, 4):
                t1 = time.time()
                Psi, kres, nmax = lod.lod_basis(pl, Phi, owner, ell, R0, AT)
                rec = evaluate(pl, Psi, Phi, owner, loads, uh, nrm, uid)
                rec.update(kkt_resid=float(kres), patch_unknowns_max=int(nmax), resid_R_old=float(r0res),
                           time_s=round(time.time() - t1, 1))
                del Psi
                res['runs'][str(ell)] = rec; save(res, out)
                print(f' ell={ell} loc ' + ' '.join(f'{k}={v:.3e}' for k, v in rec['err_loc'].items()) +
                      f' supp={rec["support"]} ({rec["time_s"]}s)', flush=True)
        save(res, out)
        print(f'  H=1/{nc} done ({round(time.time() - t0)} s)', flush=True)
        del pl, AT, gs


def oldratio(out):
    import scipy.sparse.linalg as spla
    res = {'config': {'mset': 'M1', 'kappa': 1.0, 'strips': [[33 / 64, 35 / 64]],
                      'lifting': 'lod.truncated_gamblets(radius 1)', 'fine solve': 'scipy.sparse.linalg.splu(A)',
                      'loads': {'uniform': '1', 'smooth': 'cos(4.3x)(sin(5.1y)+0.3)'}, 'code_sha256': sha()},
           'ratio_RPhi_u': {}}
    one = lambda s: 1 + 0 * s
    for nf, nc in ((64, 8), (128, 16), (128, 8), (128, 32)):
        pl = Plate(nf, nc, [(33 / 64, 35 / 64)], 1.0); lu = spla.splu(pl.A)
        Phi, owner, lab = pl.measurements('M1'); R, rres = lod.truncated_gamblets(pl, Phi, owner, 1)
        rec = {'resid_R_old': float(rres)}
        for name, F in (('uniform', pl.sep_load(one, one)),
                        ('smooth', pl.sep_load(lambda x: np.cos(4.3 * x), lambda y: np.sin(5.1 * y) + 0.3))):
            u = lu.solve(F); v = np.asarray(R @ (Phi @ u)).ravel()
            rec[name] = float(np.sqrt(v @ (pl.A @ v)) / np.sqrt(u @ (pl.A @ u)))
        res['ratio_RPhi_u'][f'h=1/{nf},H=1/{nc}'] = rec; save(res, out)
        print(f'h=1/{nf} H=1/{nc}: uniform {rec["uniform"]:.2f}, smooth {rec["smooth"]:.2f}', flush=True)
        del pl, lu, R


if __name__ == '__main__':
    if sys.argv[1] == 'liftnorm':
        liftnorm(int(sys.argv[2]), sys.argv[3], sys.argv[4])
    elif sys.argv[1] == 'oldlift':
        oldlift(sys.argv[2])
    elif sys.argv[1] == 'oldratio':
        oldratio(sys.argv[2])
    else:
        raise SystemExit(__doc__)
