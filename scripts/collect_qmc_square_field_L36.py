"""Task 2 of docs/work_order_qmc_followup.md -> data/qmc_square_field_L36.csv (finished runs only; beta = 36 and 72).
Usage: LOZENGE_REPO=... python scripts/collect_qmc_square_field_L36.py <log dir>
Runs use 100 + 300 sweeps, seed 1 (reduced from the order; one sweep takes 40-130 s). gain_m = -int_0^h m dh' by a cubic
spline with m(0) = 0; gain_m_err is statistical only and does not include the interpolation error while fields are missing."""
import csv, glob, json, os, subprocess, sys
import numpy as np
from scipy.interpolate import CubicSpline
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); d = sys.argv[1]
git = lambda *a: subprocess.check_output(['git', '-C', *a], text=True).strip()
c = [git(root, 'log', '-1', '--format=%H', '--', 'data/qmc_inputs'), git(os.environ['LOZENGE_REPO'], 'rev-parse', 'HEAD')]
R = [json.loads(l[5:]) for f in glob.glob(os.path.join(d, 'T2_b*_h*.log')) for l in open(f) if l.startswith('MERR')]
R.sort(key=lambda r: (r['beta'], r['h'])); assert all(r['L'] == 36 and r['n'] == 300 for r in R)
A = [r for r in R if r['beta'] == 36]; z = [r for r in A if r['h'] == 0]; P = [r for r in A if r['h'] > 0]
h = np.r_[0, [r['h'] for r in P]]; m = np.r_[0, [r['m'] for r in P]]; me = np.r_[0, [r['m_err'] for r in P]]
integ = lambda y: np.array([-CubicSpline(h, y).integrate(0, x) for x in h])
g = integ(m); rng = np.random.default_rng(1); ge = np.std([integ(m + rng.normal(0, me)) for _ in range(500)], 0)
G = {r['h']: (g[i + 1], ge[i + 1]) for i, r in enumerate(P)}; G[0.0] = (0., 0.)
L18 = {float(r['h']): r for r in csv.DictReader(open(os.path.join(root, 'data', 'qmc_square_field_L18.csv')))}
with open(os.path.join(root, 'data', 'qmc_square_field_L36.csv'), 'w', newline='') as f:
    w = csv.writer(f, lineterminator='\n')
    w.writerow('L,beta,h,e,e_err,m,m_err,m_over_h,gain_e,gain_e_err,gain_m,gain_m_err,ntherm,nmeas,seed,commit_lozenge_elastic_tiling,commit_lozenge_quantum_tiling'.split(','))
    for r in R:
        x = r['h']; de = ['', '']; gm = ['', '']; pull = None
        if r['beta'] == 36:
            gm = [f'{v:.6f}' for v in G[x]]
            if z:
                u, s = r['e'] - z[0]['e'], np.hypot(r['e_err'], z[0]['e_err']) if x else 0.
                de = [f'{u:.6f}', f'{s:.6f}']; pull = (u - G[x][0]) / s if x else 0
        w.writerow([36, r['beta'], x, f"{r['e']:.6f}", f"{r['e_err']:.6f}", f"{r['m']:.6f}", f"{r['m_err']:.6f}", f"{r['m']/x:.5f}" if x else ''] + de + gm + [100, 300, r['seed']] + c)
        l = L18.get(x) if r['beta'] == 36 and x else None
        print(r['beta'], x, f"m/h {r['m']/x if x else 0:.5f}({r['m_err']/x if x else 0:.5f})", 'gain', gm, de, 'pull', pull,
              '| m(L36)-m(L18) %.5f = %.2f%%' % (r['m'] - float(l['m']), 100 * (r['m'] / float(l['m']) - 1)) if l else '')
