"""Task 1 of docs/work_order_qmc_followup.md -> data/qmc_unit_tests.csv.
Usage: LOZENGE_REPO=... python scripts/collect_qmc_unit_tests.py <log dir>
U3 (square, L = 36, h = 0) was replaced by U3a-c: the Paper I repository has no L = 36 square log, and the run would take
days. References of U3: Sandvik, cond-mat/9707123, Tables I, II; L = 18 from its fit E(L) = E - 2.405/L^3 + 4.00/L^4.
beta: U3a, b at 36, U3c at 18; the references are ground-state values."""
import csv, glob, json, os, subprocess, sys
import numpy as np
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); d = sys.argv[1]
c1 = subprocess.check_output(['git', '-C', root, 'log', '-1', '--format=%H', '--', 'data/qmc_inputs'], text=True).strip()
c2 = subprocess.check_output(['git', '-C', os.environ['LOZENGE_REPO'], 'rev-parse', 'HEAD'], text=True).strip()
def load(pat): return [json.loads(l) for f in sorted(glob.glob(os.path.join(d, pat))) for l in open(f) if l.startswith('{')]
S18 = -0.669437 - 2.405 / 18**3 + 4.00 / 18**4
T = [('U1', 'q_lswtbest_M3_L36_s1.log', '1', -0.66344, 9e-5, 'Paper I staircase_v8.json M3'),
     ('U2', 'q_dice_L36_s1.log', '1', -0.63786, 3e-4, 'Paper I staircase_v8.json dice (L=24)'),
     ('U3a', 'q_square_L6_s*.log', '1-12', -0.678872, 0, 'exact, Sandvik 1997 Table I'),
     ('U3b', 'q_square_L12_s1.log', '1', -0.670685, 5e-6, 'Sandvik 1997 Table II'),
     ('U3c', 'B_L18_h0.0.log', '1', S18, 5e-6, 'Sandvik 1997 finite-size fit')]
with open(os.path.join(root, 'data', 'qmc_unit_tests.csv'), 'w', newline='') as f:
    w = csv.writer(f, lineterminator='\n')
    w.writerow('run,L,beta,h,seed,e,e_err,m,e0,reference,reference_err,pull,reference_source,commit_lozenge_elastic_tiling,commit_lozenge_quantum_tiling'.split(','))
    for run, pat, seed, ref, rer, src in T:
        r = load(pat); n = len(r); assert n == (12 if run == 'U3a' else 1)
        e = np.array([x['e'] for x in r]); m = np.mean([x['m'] for x in r]); h = r[0]['h']
        er = np.sqrt(sum(x['e_err']**2 for x in r)) / n
        if n > 1: er = max(er, e.std(ddof=1) / np.sqrt(n))
        e0 = e.mean() + h * m; row = [run, r[0]['L'], r[0]['beta'], h, seed, f'{e.mean():.6f}', f'{er:.6f}', f'{m:.6f}', f'{e0:.6f}', f'{ref:.6f}', rer, f'{(e0-ref)/np.hypot(er, rer):.2f}', src, c1, c2]
        w.writerow(row); print(*row[:12])
