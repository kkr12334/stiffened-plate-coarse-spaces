import json, glob, sys
for f in sorted(glob.glob(sys.argv[1] if len(sys.argv)>1 else '[CDEF]_*.json')):
    d=json.load(open(f)); c=d['config']; r=d['ref']
    print(f"{f}: nf={c['nf']} {c['geom']} k={c['kappa']:.0e} {c['mset']} {c['lifting']} m={r['m']} condS={r['condS']:.2e} ideal(uni/V1/sm/pa)={r['ideal_err']['uniform']:.1e}/{r['ideal_err']['V1affine']:.1e}/{r['ideal_err']['smooth']:.1e}/{r['ideal_err']['patch']:.1e} peakref={r.get('peak_rss_MB_after_ref')}")
    for e,x in d['runs'].items():
        L=x['err_loc']; D=x['err_diff']; s=x['support']
        print(f"  {e}: loc uni {L['uniform']:.3e} V1 {L['V1affine']:.3e} sm {L['smooth']:.3e} pa {L['patch']:.3e} | diff uni {D['uniform']:.2e} sm {D['smooth']:.2e} pa {D['patch']:.2e} | PhiPsi-I {x['PhiPsi_minus_I']:.0e} kkt {x['kkt_resid']:.0e}/{x['kkt_resid_scaled']:.0e} cond {x['condAH_raw']:.2e}/{x['condAH_scaled']:.2e} rad {s['max_cheb_radius']} supp {s['mean_support_cells_over_nc2']:.3f} nnz {s['nnz_over_nm']:.3f} t {x['time_s']}s pk {x.get('peak_rss_MB_after_basis')}")
