"""Decay diagnostic for the ideal (global) basis, over ALL canonical basis functions (26 Nov 2026).

Predeclared in ../runs3/PLAN_C1_2026-11-26.txt.  Uses the release-1.4 modules in ../code read-only.

For every functional j (owner cell (ox, oy), label c1/cx/cy or p1/ps/pn, ...) the ideal basis function is
    psi_j = argmin { a(psi, psi) : Phi psi = e_j } = A^{-1} Phi^T S^{-1} e_j,   S = Phi A^{-1} Phi^T,
with the implemented (row-normalized) Phi.  Its energy is split over coarse cells, E_K = a_K(psi_j, psi_j),
and three squared energy fractions are reported for k = 2, 4, 6:
    along  : cells with |cx - ox| > k   (x runs along the strips)
    across : cells with |cy - oy| > k
    cheb   : cells with max(|cx - ox|, |cy - oy|) > k
usage: python decay_diag.py --nf 128 --nc 16 --kappa 1e4 --mset M3 --out FILE.json
"""
import os, sys, json, time, argparse
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(k, '1')
import numpy as np, scipy.sparse as sp, scipy.linalg as sla

CODE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
sys.path.insert(0, CODE)
from plate_t1 import Plate  # noqa: E402
from solvers import GlobalSolve  # noqa: E402

GEOM = {'w32': [(17/64, 19/64), (33/64, 35/64), (49/64, 51/64)]}
KS = (2, 4, 6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nf', type=int, required=True); ap.add_argument('--nc', type=int, required=True)
    ap.add_argument('--kappa', type=float, required=True); ap.add_argument('--mset', required=True)
    ap.add_argument('--geom', default='w32'); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    t0 = time.time()
    pl = Plate(a.nf, a.nc, GEOM[a.geom], a.kappa)
    gs = GlobalSolve(pl.A)
    Phi, owner, lab = pl.measurements(a.mset)
    m, n, nc, r = Phi.shape[0], pl.n, pl.nc, pl.r
    PhiT = Phi.T.tocsc()
    Y = np.zeros((n, m))
    for b0 in range(0, m, 64):
        Y[:, b0:b0+64] = gs.solve(PhiT[:, b0:b0+64].toarray())
    S = Phi @ Y; S = (S + S.T) / 2
    cS = sla.cho_factor(S)
    I = np.eye(m)
    X = sla.cho_solve(cS, I)
    X += sla.cho_solve(cS, I - S @ X)            # one step of iterative refinement for S^{-1}
    Psi = Y @ X                                  # Psi = A^{-1} Phi^T S^{-1}
    del Y, X, gs
    PP = np.asarray((Phi @ Psi))
    phipsi = float(np.abs(PP - np.eye(m)).max()); del PP
    # element -> coarse cell aggregation
    ce = (pl.ex // r) * nc + (pl.ey // r)
    Agg = sp.csr_matrix((np.ones(len(ce)), (ce, np.arange(len(ce)))), shape=(nc * nc, len(ce)))
    Ecell = np.zeros((m, nc * nc))
    full = np.zeros((pl.lx.N * pl.NY, 64))
    for b0 in range(0, m, 64):
        B = min(64, m - b0)
        full[:] = 0.0
        full[pl.free, :B] = Psi[:, b0:b0+B]
        V = full[pl.eidx, :B]                        # (Ne, 16, B)
        e = pl.De[:, None] * np.einsum('eib,ij,ejb->eb', V, pl.Kloc, V, optimize=True)
        Ecell[b0:b0+B] = (Agg @ e).T
    del Psi, full
    own = np.array(owner)
    cx = np.repeat(np.arange(nc), nc); cy = np.tile(np.arange(nc), nc)   # cell index = cx*nc + cy
    dx = np.abs(cx[None, :] - own[:, 0:1]); dy = np.abs(cy[None, :] - own[:, 1:2])
    tot = Ecell.sum(axis=1)
    tails = {}
    for k in KS:
        tails[k] = {'along': (Ecell * (dx > k)).sum(axis=1) / tot,
                    'across': (Ecell * (dy > k)).sum(axis=1) / tot,
                    'cheb': (Ecell * (np.maximum(dx, dy) > k)).sum(axis=1) / tot}
    lab = np.array(lab)
    groups = {'all': np.ones(m, bool), 'cell': np.char.startswith(lab, 'c'), 'piece': np.char.startswith(lab, 'p')}
    piece_rows = sorted(set(int(c[1]) for c, l in zip(owner, lab) if l.startswith('p')))
    groups['cell_in_strip_row'] = groups['cell'] & np.isin(own[:, 1], piece_rows)
    groups['cell_off_strip_row'] = groups['cell'] & ~np.isin(own[:, 1], piece_rows)
    summ = {}
    for g, sel in groups.items():
        if not sel.any():
            continue
        idx = np.where(sel)[0]
        summ[g] = {'count': int(len(idx))}
        for k in KS:
            for d in ('along', 'across', 'cheb'):
                v = tails[k][d][idx]; j = int(idx[np.argmax(v)])
                summ[g][f'{d}_k{k}'] = {'max': float(v.max()), 'median': float(np.median(v)),
                                        'argmax_owner': [int(own[j, 0]), int(own[j, 1])], 'argmax_label': str(lab[j])}
    # single-function check against the published table: label 'cy' of cell (8, 8) at nc = 16
    check = None
    if nc == 16:
        j = [i for i in range(m) if tuple(owner[i]) == (8, 8) and lab[i] == 'cy'][0]
        check = {f'along_k{k}': float(tails[k]['along'][j]) for k in KS}
    res = {'config': {'nf': a.nf, 'nc': nc, 'kappa': a.kappa, 'mset': a.mset, 'geom': a.geom,
                      'strips': GEOM[a.geom], 'tails': 'squared energy fractions over coarse cells',
                      'basis': 'ideal: argmin a(psi,psi) s.t. Phi psi = e_j, implemented row-normalized Phi'},
           'm': int(m), 'n': int(n), 'PhiPsi_minus_I': phipsi, 'summary': summ, 'check_cy_8_8': check,
           'time_s': round(time.time() - t0, 1)}
    np.savez_compressed(os.path.splitext(a.out)[0] + '_Ecell.npz', Ecell=Ecell, owner=own, label=lab)
    json.dump(res, open(a.out, 'w'), indent=1)
    print(json.dumps({'m': m, 'PhiPsi-I': phipsi, 'check': check, 'time_s': res['time_s']}), flush=True)
    for g in summ:
        s = summ[g]
        print(g, s['count'], ' '.join(f"{d}{k}={s[f'{d}_k{k}']['max']:.1e}" for k in KS for d in ('along', 'across')),
              flush=True)


if __name__ == '__main__':
    main()
