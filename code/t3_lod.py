"""Runner (stage 3): localized-basis Galerkin errors with a same-mesh ideal reference.
usage: python3 t3_lod.py --nf 128 --nc 16 --geom w32 --kappa 1e4 --mset M3 --ells 2,3,4 --lifting lift2 --out FILE.json
       --lifting trunc4  -> truncated gamblets with 4 layers used directly (ells ignored)
Refuses to run if FILE.json exists with a different stored configuration."""
import numpy as np, scipy.sparse as sp, scipy.linalg as sla, json, time, argparse, os, sys, hashlib
from plate_t1 import Plate
from lod import cell_stiffness
from lift2 import build_R
from solvers import GlobalSolve
import lod2
import lod3
import resource

def peak_mb():
    """VmHWM (peak RSS since the last reset) in MB"""
    for line in open('/proc/self/status'):
        if line.startswith('VmHWM'): return round(int(line.split()[1])/1024, 1)

def reset_peak():
    try:
        open('/proc/self/clear_refs', 'w').write('5')
    except Exception: pass

GEOM = {'w32': [(17/64, 19/64), (33/64, 35/64), (49/64, 51/64)],
        'w64': [(35/128, 37/128), (67/128, 69/128), (99/128, 101/128)],
        'w48': [(13/48, 14/48), (25/48, 26/48), (37/48, 38/48)],   # width H/3 at H=1/16; 4h wide at nf=192
        'small': [(17/64, 19/64), (49/64, 51/64)]}
CODE = ['plate_t1.py', 'lod.py', 'lift2.py', 'solvers.py', 'lod2.py', 'lod3.py', 't3_lod.py']
HERE = os.path.dirname(os.path.abspath(__file__))


def sha(f):
    return hashlib.sha256(open(os.path.join(HERE, f), 'rb').read()).hexdigest()


def make_loads(pl):
    """exact definitions of t1_lod.py"""
    nc = pl.nc; H = pl.H
    rng = np.random.default_rng(0); coef = rng.standard_normal((nc, nc, 3))
    one = lambda s: 1+0*s
    F = np.zeros(pl.n)
    for cx in range(nc):
        for cy in range(nc):
            xa, ya = cx*H, cy*H; xc, yc = xa+H/2, ya+H/2; c = coef[cx, cy]
            F += c[0]*pl.sep_load(one, one, xa, xa+H, ya, ya+H)
            F += c[1]*pl.sep_load(lambda x, xc=xc: (x-xc)/H, one, xa, xa+H, ya, ya+H)
            F += c[2]*pl.sep_load(one, lambda y, yc=yc: (y-yc)/H, xa, xa+H, ya, ya+H)
    return {'V1affine': F, 'uniform': pl.sep_load(one, one),
            'smooth': pl.sep_load(lambda x: np.cos(4.3*x), lambda y: np.sin(5.1*y)+0.3),
            'patch': pl.sep_load(one, one, 52/128, 60/128, 77/128, 85/128)}


def coarse_matrix(A, Psi, bs=64):
    m = Psi.shape[1]; AH = np.zeros((m, m))
    for b0 in range(0, m, bs):
        P = Psi[:, b0:b0+bs]
        P = P.toarray() if sp.issparse(P) else P
        AP = A @ P
        AH[:, b0:b0+bs] = (Psi.T @ AP) if not sp.issparse(Psi) else (Psi.T @ AP)
        del AP
    return (AH+AH.T)/2


def support_stats(pl, Psi, owner):
    nf, r, nc = pl.nf, pl.r, pl.nc
    ix = pl.nodex[pl.free]; iy = pl.nodey[pl.free]
    xl = np.clip((ix-1)//r, 0, nc-1); xh = np.clip(ix//r, 0, nc-1)
    yl = np.clip((iy-1)//r, 0, nc-1); yh = np.clip(iy//r, 0, nc-1)
    m = Psi.shape[1]; rad = np.zeros(m, int); ncell = np.zeros(m, int); nnz = 0
    P = sp.csc_matrix(Psi) if not sp.issparse(Psi) else Psi.tocsc()
    for j in range(m):
        s_, e_ = P.indptr[j], P.indptr[j+1]; vals = P.data[s_:e_]; ind = P.indices[s_:e_]
        nnz += int(np.count_nonzero(vals))
        mx = np.abs(vals).max()
        idx = ind[np.abs(vals) > 1e-12*mx]
        ox, oy = owner[j]
        cxs = np.concatenate([xl[idx], xh[idx], xl[idx], xh[idx]]); cys = np.concatenate([yl[idx], yl[idx], yh[idx], yh[idx]])
        rad[j] = int(max(np.abs(cxs-ox).max(), np.abs(cys-oy).max()))
        ncell[j] = len(np.unique(cxs*nc+cys))
    return {'max_cheb_radius': int(rad.max()), 'mean_support_cells_over_nc2': float(ncell.mean()/nc**2),
            'nnz_over_nm': float(nnz/(Psi.shape[0]*m))}


def evaluate(pl, Psi, Phi, owner, loads, uh, nrm, uid):
    m = Psi.shape[1]; A = pl.A
    rec = {}
    PP = Phi @ Psi; PP = PP.toarray() if sp.issparse(PP) else np.asarray(PP)
    rec['PhiPsi_minus_I'] = float(np.abs(PP - np.eye(m)).max())
    AH = coarse_matrix(A, Psi)
    ev = np.linalg.eigvalsh(AH); d = 1/np.sqrt(np.diag(AH)); evs = np.linalg.eigvalsh(AH*d[:, None]*d[None, :])
    rec['condAH_raw'] = float(ev.max()/ev.min()); rec['condAH_scaled'] = float(evs.max()/evs.min())
    cA = sla.cho_factor(AH)
    en = lambda v: float(np.sqrt(v @ (A @ v)))
    el, ei, ed = {}, {}, {}
    for k, F in loads.items():
        c = sla.cho_solve(cA, Psi.T @ F); ul = Psi @ c; ul = np.asarray(ul).ravel()
        el[k] = en(uh[k]-ul)/nrm[k]; ei[k] = en(uh[k]-uid[k])/nrm[k]; ed[k] = en(uid[k]-ul)/nrm[k]
    rec['err_loc'] = el; rec['err_ideal'] = ei; rec['err_diff'] = ed
    rec['support'] = support_stats(pl, Psi, owner)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nf', type=int, required=True); ap.add_argument('--nc', type=int, required=True)
    ap.add_argument('--geom', required=True); ap.add_argument('--kappa', type=float, required=True)
    ap.add_argument('--mset', required=True); ap.add_argument('--ells', default='')
    ap.add_argument('--lifting', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    strips = GEOM[a.geom]
    config = {'nf': a.nf, 'nc': a.nc, 'geom': a.geom, 'strips': [list(s) for s in strips], 'kappa': a.kappa,
              'mset': a.mset, 'loads': ['V1affine', 'uniform', 'smooth', 'patch'], 'lifting': a.lifting,
              'corrector_solver': 'kkt_solve_general(scaled, 2 refinements)',
              'global_solver': 'GlobalSolve(scaled splu, 2 refinements)', 'ideal_ref': 'same mesh, Cholesky of S',
              'coarse_solver': 'Cholesky of the raw coarse matrix A_H (no diagonal scaling)',
              'code_sha256': {f: sha(f) for f in CODE}}
    config = json.loads(json.dumps(config))
    if os.path.exists(a.out):
        res = json.load(open(a.out))
        if res.get('config') != config:
            diff = [k for k in set(config) | set(res.get('config', {})) if config.get(k) != res.get('config', {}).get(k)]
            print(f'REFUSE: {a.out} exists with a different configuration; fields differ: {diff}', flush=True); sys.exit(2)
    else:
        res = {'config': config, 'runs': {}}
    T0 = time.time()
    pl = Plate(a.nf, a.nc, strips, a.kappa); gs = GlobalSolve(pl.A)
    loads = make_loads(pl)
    uh = {}; fres = {}
    for k, F in loads.items():
        uh[k] = gs.solve(F); fres[k] = gs.last_resid
    en = lambda v: float(np.sqrt(v @ (pl.A @ v)))
    nrm = {k: en(u) for k, u in uh.items()}
    Phi, owner, lab = pl.measurements(a.mset); m = Phi.shape[0]
    PhiT = Phi.T.tocsc(); S = np.zeros((m, m))
    for b0 in range(0, m, 64):
        S[:, b0:b0+64] = Phi @ gs.solve(PhiT[:, b0:b0+64].toarray())
    S = (S+S.T)/2; evS = np.linalg.eigvalsh(S); cS = sla.cho_factor(S)
    uid = {k: gs.solve(PhiT @ sla.cho_solve(cS, Phi @ u)) for k, u in uh.items()}
    ideal = {k: en(uh[k]-uid[k])/nrm[k] for k in uh}
    pk_ref = peak_mb()   # release 1.0: high-water mark of the reference stage, recorded BEFORE the counter is reset
    del gs; import gc; gc.collect(); reset_peak()   # free the global factorisation; later peaks are per localized stage
    G = (Phi @ Phi.T).toarray()
    ref = {'n': int(pl.n), 'm': int(m), 'fine_resid': fres, 'condS': float(evS.max()/evS.min()),
           'gram_min_eig': float(np.linalg.eigvalsh(G).min()), 'ideal_err': ideal, 'setup_s': round(time.time()-T0, 1),
           'peak_rss_MB_ref_stage': pk_ref, 'peak_rss_MB_after_ref': peak_mb()}
    if 'ref' in res and res['ref']['ideal_err'] != ideal:
        ref['previous_ideal_err_in_file'] = res['ref']['ideal_err']
    res['ref'] = ref
    json.dump(res, open(a.out, 'w'), indent=1)
    print(f'[{a.out}] n={pl.n} m={m} condS={ref["condS"]:.2e} ideal ' + ' '.join(f'{k}={v:.2e}' for k, v in ideal.items()) +
          f' fineres={max(fres.values()):.1e} ({ref["setup_s"]}s)', flush=True)
    AT = cell_stiffness(pl)
    if a.lifting == 'lift2':
        t1 = time.time(); R, Rt, info = build_R(pl, Phi, owner, AT); del Rt
        info['time_s'] = round(time.time()-t1, 1); info['peak_rss_MB_after_R'] = peak_mb(); res['R_info'] = info
        for ell in [int(e) for e in a.ells.split(',') if e]:
            if str(ell) in res['runs']: print(f'ell={ell} already in file, skip', flush=True); continue
            t2 = time.time()
            Psi, kres, nmax, kres_s = lod3.lod_basis_lean(pl, Phi, owner, ell, R, AT)
            tb = time.time()-t2; pk_basis = peak_mb()
            rec = evaluate(pl, Psi, Phi, owner, loads, uh, nrm, uid)
            rec.update(kkt_resid=kres, kkt_resid_scaled=kres_s, patch_unknowns_max=int(nmax),
                       basis_time_s=round(tb, 1), time_s=round(time.time()-t2, 1), basis_routine='lod3.lod_basis_lean',
                       peak_rss_MB_after_basis=pk_basis, peak_rss_MB_after_eval=peak_mb())
            del Psi
            res['runs'][str(ell)] = rec; json.dump(res, open(a.out, 'w'), indent=1)
            print(f' ell={ell} loc ' + ' '.join(f'{k}={v:.3e}' for k, v in rec['err_loc'].items()) +
                  ' | diff ' + ' '.join(f'{k}={v:.2e}' for k, v in rec['err_diff'].items()) +
                  f' | PhiPsi-I={rec["PhiPsi_minus_I"]:.1e} kkt={kres:.1e}/{kres_s:.1e} cond={rec["condAH_raw"]:.2e}/{rec["condAH_scaled"]:.2e}'
                  f' supp={rec["support"]} ({rec["time_s"]}s)', flush=True)
    elif a.lifting.startswith('trunc'):
        L = int(a.lifting[5:]); key = f'L{L}'
        if key not in res['runs']:
            t2 = time.time()
            Psi, kres, kres_s, nmax = lod2.truncated_gamblets(pl, Phi, owner, L)
            Psi = Psi.toarray(); tb = time.time()-t2
            rec = evaluate(pl, Psi, Phi, owner, loads, uh, nrm, uid)
            rec.update(kkt_resid=kres, kkt_resid_scaled=kres_s, patch_unknowns_max=nmax, basis_time_s=round(tb, 1),
                       time_s=round(time.time()-t2, 1))
            del Psi
            res['runs'][key] = rec; json.dump(res, open(a.out, 'w'), indent=1)
            print(f' {key} loc ' + ' '.join(f'{k}={v:.3e}' for k, v in rec['err_loc'].items()) +
                  ' | diff ' + ' '.join(f'{k}={v:.2e}' for k, v in rec['err_diff'].items()) +
                  f' | PhiPsi-I={rec["PhiPsi_minus_I"]:.1e} kkt={kres:.1e}/{kres_s:.1e} cond={rec["condAH_raw"]:.2e}/{rec["condAH_scaled"]:.2e}'
                  f' supp={rec["support"]} ({rec["time_s"]}s)', flush=True)
    else:
        raise ValueError(a.lifting)
    res['peak_rss_MB_whole_job'] = max(pk_ref, peak_mb()); res['total_s'] = round(time.time()-T0, 1)
    json.dump(res, open(a.out, 'w'), indent=1)
    print('done', round(time.time()-T0), 's; whole-job peak', res['peak_rss_MB_whole_job'], 'MB', flush=True)


if __name__ == '__main__':
    main()
