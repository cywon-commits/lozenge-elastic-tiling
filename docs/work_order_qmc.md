# Work order: QMC energies of the low-elastic-cost arrangements

Goal: decide by QMC whether the M/M_dice = 1/3 arrangement with the lowest acoustic cost lies below the square-dice
chord in quantum energy. LSWT predicts 3.1e-3 J below the chord. If it does, this crystal stays on the convex hull of
E + g c for every g (without the spin-flop term), because its elastic cost c = 0.421 is also below the chord (0.444).

## Model

H = J sum_<ij> S_i . S_j over the satisfied bonds of the tiling only (J' = 0), S = 1/2, J = 1 > 0 (antiferromagnetic),
field h along z. Lattice: L x L periodic torus of the triangular lattice with the frustrated bonds removed.

## Inputs

`data/qmc_inputs/` (built by `scripts/make_qmc_inputs.py`; each pickle is the set of removed bonds, the format of Paper I):

| file | M/M_dice | L | S_lieb | field h for the run |
|---|---|---|---|---|
| `x1over3_min_c_L36.pkl` | 1/3 | 36 | 72 | 0.14 |
| `x1over6_min_c_L36.pkl` | 1/6 | 36 | 36 | 0.13 |
| `x3over5_min_c_with_hubs_L30.pkl` | 3/5 | 30 | 90 | 0.22 |

## Method

Use the SSE code of Paper I unchanged (`code/qmc_ckpt.py` in cywon-commits/lozenge-quantum-tiling), with the same
parameters as its 1/3 crystal (`code/qnew_run.sh`):

```bash
cd lozenge-quantum-tiling/data
python3 ../code/qmc_ckpt.py <path>/x1over3_min_c_L36.pkl 36 36 0.14 1200 6000 <seed>   # L beta h ntherm nmeas seed
```

- beta = 36, 1200 thermalisation + 6000 measurement sweeps, seeds 1, 2, 3 for each structure. The run checkpoints every
  90 s and resumes when restarted with the same arguments.
- The field keeps the system in the Lieb sector. Zero-field energy per site: e0 = e + h m. Check that the measured m
  equals S_lieb / N; if it does not, the field is outside the plateau and must be changed.
- For the 3/5 structure use L = 30 (the cell does not fit L = 36).

## Unit tests (must pass before the new runs are trusted)

Reproduce Paper I, `data/paper/staircase_v8.json`: 1/3 crystal `data/qnew/lswtbest_M3_L36.pkl` at h = 0.14 gives
e0 = -0.66344(9); square -0.669437; dice -0.63786.

## Output

`data/qmc_<name>_s<seed>.json` with L, beta, h, seed, e, e_err, m, e0, and the commit hashes of both repositories.
Then a summary table `data/qmc_new_arrangements.csv`: structure, e0 (seed average), error, and the depth
de = e0 - [e_sq + (e_dice - e_sq) x] with x = M/M_dice, e_sq = -0.669437, e_dice = -0.63786.

## Verdict

Pass if de < 0 for the 1/3 arrangement by more than three standard errors. Reference: the Paper I 1/3 crystal has
de = -4.53(9)e-3 J and acoustic cost c = 0.772; the new arrangement has c = 0.421.
