"""Collect the logs of qmc_ckpt.py (Paper I) for the new arrangements into data/qmc_<name>_s<seed>.json and
data/qmc_new_arrangements.csv. See docs/work_order_qmc.md.

Usage:  LOZENGE_REPO=/path/to/lozenge-quantum-tiling python scripts/collect_qmc.py <dir with q_<name>_L<L>_s<seed>.log>
"""
import csv, json, os, subprocess, sys
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.join(here, '..'); logs = sys.argv[1]
ESQ, ED = -0.669437, -0.63786
RUNS = {'x1over3_min_c': (1/3, 36, 0.14), 'x1over6_min_c': (1/6, 36, 0.13), 'x3over5_min_c_with_hubs': (3/5, 30, 0.22)}
SEEDS = (1, 2, 3)
rev = lambda d: subprocess.check_output(['git', '-C', d, 'rev-parse', 'HEAD'], text=True).strip()
# provenance: the commit of this repository that holds the input pickles, and that of the QMC code
inp = subprocess.check_output(['git', '-C', root, 'log', '-1', '--format=%H', '--', 'data/qmc_inputs'], text=True).strip()
code = rev(os.environ['LOZENGE_REPO'])
rows = []
for name, (x, L, h) in RUNS.items():
    e0 = []; er = []; ms = []
    for s in SEEDS:
        lines = [l for l in open(os.path.join(logs, f'q_{name}_L{L}_s{s}.log')) if l.startswith('{')]
        assert len(lines) == 1, (name, s)
        r = json.loads(lines[0]); N = L * L; mL = r['S_lieb'] / N
        assert (r['L'], r['h']) == (L, h) and abs(6 * mL - x) < 1e-9
        out = dict(structure=name, L=L, beta=r['beta'], h=h, seed=s, ntherm=1200, nmeas=6000, S_lieb=r['S_lieb'],
                   e=r['e'], e_err=r['e_err'], m=r['m'], m_lieb=mL, e0=r['e'] + h * r['m'],
                   commit_lozenge_elastic_tiling=inp, commit_lozenge_quantum_tiling=code)
        json.dump(out, open(os.path.join(root, 'data', f'qmc_{name}_s{s}.json'), 'w'), indent=1)
        e0.append(out['e0']); er.append(r['e_err']); ms.append(r['m'])
    n = len(e0); mean = np.mean(e0)
    stat = np.sqrt(np.sum(np.square(er))) / n; scat = np.std(e0, ddof=1) / np.sqrt(n)
    err = max(stat, scat)          # conservative: larger of binning error and seed-to-seed scatter
    de = mean - (ESQ + (ED - ESQ) * x)
    rows.append([name, f'{x:.6f}', L, h, n, f'{np.mean(ms):.6f}', f'{mL:.6f}', f'{mean:.6f}', f'{err:.6f}',
                 f'{stat:.6f}', f'{scat:.6f}', f'{de:.6f}', f'{de / err:.1f}'])
    print(*rows[-1])
with open(os.path.join(root, 'data', 'qmc_new_arrangements.csv'), 'w', newline='') as f:
    w = csv.writer(f, lineterminator='\n')
    w.writerow('structure,M_over_Mdice,L,h,n_seeds,m,m_lieb,e0,e0_err,err_binning,err_seed_scatter,de,de_over_err'.split(','))
    w.writerows(rows)
