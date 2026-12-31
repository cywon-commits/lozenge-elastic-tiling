"""Build the QMC input pickles (sets of removed bonds on an L x L torus) for the structures in
data/structures_for_qmc.json, using the lattice code of the Paper I repository.

Usage:  LOZENGE_REPO=/path/to/lozenge-quantum-tiling python scripts/make_qmc_inputs.py
Output: data/qmc_inputs/<name>_L<L>.pkl  (same format that qmc_ckpt.py of Paper I reads)
"""
import json, os, pickle, sys
here = os.path.dirname(os.path.abspath(__file__))
repo = os.environ.get('LOZENGE_REPO')
if not repo: sys.exit('set LOZENGE_REPO to a clone of cywon-commits/lozenge-quantum-tiling')
sys.path.insert(0, os.path.join(repo, 'code'))
import periodic
from qmc_tiling import lieb

LS = {'x1over3_min_c': 36, 'x1over6_min_c': 36, 'x3over5_min_c_with_hubs': 30}   # torus size compatible with each cell
S = json.load(open(os.path.join(here, '..', 'data', 'structures_for_qmc.json')))['structures']
out = os.path.join(here, '..', 'data', 'qmc_inputs'); os.makedirs(out, exist_ok=True)
for name, s in S.items():
    L = LS[name]; p, q, sh = s['cell']
    assert L % p == 0 and L % q == 0 and ((L // q) * sh) % p == 0, (name, L)
    T = periodic.replicate(periodic.Cell(p, q, sh), [tuple(t) for t in s['tiling']], L)
    assert not T.check_pairing()
    S_lieb = lieb(T); m = S_lieb / T.N
    assert abs(6 * m - s['M_over_Mdice']) < 1e-9, (name, m)
    f = os.path.join(out, f'{name}_L{L}.pkl'); pickle.dump(T.removed, open(f, 'wb'))
    print(f'{name}: L={L} N={T.N} S_lieb={S_lieb} M/M_dice={6*m:.4f} -> {os.path.relpath(f)}')
