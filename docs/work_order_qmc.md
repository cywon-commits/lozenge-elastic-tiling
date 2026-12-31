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

## Task B: square lattice in a field (spin-flop term)

Goal: the energy gain of the canted square (stripe) state, G_sq(h) - G_sq(0), up to h = 1.5 J. The hull analysis so far
used a constant susceptibility, -chi h^2 / 2 with chi = 0.065/J; whether the 1/3 and 3/5 plateaus survive at
g ~ 0.03-0.1 J depends on the field dependence of chi.

- Structure: the square-type (stripe) tiling of Paper I, `data/paper/structs_L36.pkl` key `square`, L = 36.
- Runs: `qmc_ckpt.py` at beta = 36, h = 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.5, one seed each (1200 + 6000 sweeps).
- The printed e already contains the Zeeman term, so G_sq(h) = e(h). Report e(h), its error and m(h).
- Unit test: e(h -> 0) agrees with the Paper I value -0.669437 within the finite-size shift of L = 36, and m(h)/h at small h
  is close to 0.065-0.075.
- Output: `data/qmc_square_field.csv` with columns h, e, e_err, m, m_err.
