"""Collect the preliminary L = 18, beta = 18 square-lattice field runs (Task B at reduced size) into
data/qmc_square_field_L18.csv.   Usage: python scripts/collect_qmc_square_field.py <dir with B_L18_h*.log>

gain_e   = e(h) - e(0), direct difference
gain_m   = -int_0^h m dh', cubic spline through the measured m(h) with m(0) = 0 (dG/dh = -m); much smaller error
gain_chi = -0.065 h^2 / 2, the constant-susceptibility form used so far
gain_m_err propagates the statistical errors of m only (no interpolation or finite-size error).
"""
import csv, glob, json, os, sys
import numpy as np
from scipy.interpolate import CubicSpline
R = [json.loads(l[5:]) for f in glob.glob(os.path.join(sys.argv[1], 'B_L18_h*.log')) for l in open(f) if l.startswith('MERR')]
R.sort(key=lambda r: r['h']); assert len(R) == 11 and all((r['L'], r['beta'], r['n']) == (18, 18, 6000) for r in R)
h, e, ee, m, me = (np.array([r[k] for r in R]) for k in ('h', 'e', 'e_err', 'm', 'm_err'))
def integ(y):
    y = y.copy(); y[0] = 0; return np.array([-CubicSpline(h, y).integrate(0, x) for x in h])
g = integ(m); rng = np.random.default_rng(1); ge = np.std([integ(m + rng.normal(0, me)) for _ in range(500)], 0)
trap = -np.array([np.trapezoid(np.r_[0, m[1:]][:i + 1], h[:i + 1]) for i in range(len(h))])
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'qmc_square_field_L18.csv')
with open(out, 'w', newline='') as f:
    w = csv.writer(f, lineterminator='\n')
    w.writerow('L,beta,h,e,e_err,m,m_err,m_over_h,gain_e,gain_e_err,gain_m,gain_m_err,gain_chi0.065'.split(','))
    for i in range(len(h)):
        w.writerow([18, 18, h[i], f'{e[i]:.6f}', f'{ee[i]:.6f}', f'{m[i]:.6f}', f'{me[i]:.6f}', f'{m[i]/h[i]:.5f}' if h[i] else '',
                    f'{e[i]-e[0]:.6f}', f'{np.hypot(ee[i], ee[0]) if i else 0:.6f}', f'{g[i]:.6f}', f'{ge[i]:.6f}', f'{-.0325*h[i]**2:.6f}'])
        d = (e[i]-e[0]-g[i]) / np.hypot(ee[i], ee[0]) if i else 0
        print(h[i], f'gain_e {1e3*(e[i]-e[0]):.2f} gain_m {1e3*g[i]:.3f} trapezoid {1e3*trap[i]:.3f} chi {-32.5*h[i]**2:.2f} pull {d:.1f}')
