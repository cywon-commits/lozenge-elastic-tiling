# Work order 2: unit-test record, square lattice in a field at L = 36, finite-size check

Follow-up to `docs/work_order_qmc.md`. Status of the first order (branch `claude/qmc-new-arrangements`): the three new
arrangements are done (`data/qmc_new_arrangements.csv`); the 1/3 arrangement passed (de = -4.51e-3 J, equal to the Paper I
1/3 crystal within 0.12e-3 J). Open points: no record of the unit test in the repository, and Task B was run only at
L = beta = 18.

Code: `code/qmc_ckpt.py` of https://github.com/cywon-commits/lozenge-quantum-tiling, unchanged.
Arguments: `<pkl> L beta h ntherm nmeas seed`. The printed `e` contains the Zeeman term; zero-field energy e0 = e + h m.
Run the tasks in the order below; commit after each task.

## Task 1: unit-test record (first, about 3 runs)

Purpose: show that this setup reproduces Paper I, so that the new numbers can be quoted next to the old ones.

| run | input (Paper I repository) | L | beta | h | seed | reference |
|---|---|---|---|---|---|---|
| U1 | `data/qnew/lswtbest_M3_L36.pkl` | 36 | 36 | 0.14 | 1 | e0 = -0.66344(9), `data/paper/staircase_v8.json` key `M3`; the old log is `data/qnew/q_M3_s1.log` |
| U2 | `data/paper/structs_L36.pkl` key `dice` (write the set to a pickle first) | 36 | 36 | field used in Paper I for dice (see its logs) | 1 | e0 = -0.63786(30) |
| U3 | same file, key `square` | 36 | 36 | 0 | 1 | the L = 36 square value in the Paper I logs; note that -0.669437 in `staircase_v8.json` is the thermodynamic-limit value, so compare with the L = 36 log, not with that number |

Sweeps: 1200 + 6000. Pass: each e0 within 3 combined standard errors of its reference. With the same seed and code, U1
should reproduce the old log exactly; say so if it does.
Output: `data/qmc_unit_tests.csv` with columns run, L, beta, h, seed, e, e_err, m, e0, reference, reference_err, pull.
If a test fails, stop and report; do not run Task 2.

## Task 2: square lattice in a field at L = 36 (main task)

Purpose: the spin-flop gain of the canted stripe state, G_sq(h) - G_sq(0), which decides where the 1/3 plateau ends
(g about 0.03 J) and the field of the direct square -> dice jump at g >= 0.094 J. The L = 18 data stop at h = 1.5 and
show m/h rising from 0.069 to 0.092; the jump at large g lies beyond h = 1.5.

- Structure: `structs_L36.pkl` key `square`, L = 36, beta = 36, seed 1.
- Fields: h = 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0 (15 runs).
- Sweeps: 1200 + 6000 for h <= 0.3; 1200 + 3000 is enough for h >= 0.4, where the error of m is already tiny.
- Temperature check: repeat h = 0.05 and 0.1 at beta = 72. At L = 18 the value m/h = 0.058 at h = 0.1 was low; this
  shows whether that was temperature or size.
- Gain: G_sq(h) - G_sq(0) = - integral of m dh (dG/dh = -m), as in `scripts/collect_qmc_square_field.py`; also report
  the direct difference e(h) - e(0) as a cross-check.
- Output: `data/qmc_square_field_L36.csv` with columns L, beta, h, e, e_err, m, m_err, m_over_h, gain_e, gain_e_err,
  gain_m, gain_m_err. Keep `data/qmc_square_field_L18.csv` as it is.
- Checks to report: (i) m/h at small h against 0.065-0.075; (ii) gain_m against gain_e (pull below 3 at every field);
  (iii) the largest difference between L = 18 and L = 36 in m at equal h.

If the 15 runs do not fit in the session, do them in this order and commit what is finished:
h = 0.2, 0.5, 1.0, 1.5, 2.0, 3.0, then 0.1, 0.3, 0.8, 2.5, then the rest.

## Task 3: finite-size check of the 1/3 arrangement (last, 2 runs)

- `data/qmc_inputs/` holds only L = 36. Build L = 24 for `x1over3_min_c` by setting `LS['x1over3_min_c'] = 24` in a copy
  of `scripts/make_qmc_inputs.py` (the 6 x 6 cell fits L = 24), and for the Paper I 1/3 crystal use its own cell if an
  L = 24 replica exists; if it does not fit L = 24, skip that half and say so.
- Run at beta = 36, h = 0.14, seed 1, 1200 + 6000 sweeps.
- Output: append to `data/qmc_new_arrangements.csv` as a separate table `data/qmc_finite_size.csv` (structure, L, e0,
  e0_err). The quantity of interest is e0(L = 24) - e0(L = 36) for the new arrangement.

## Record keeping

- Every output row carries both commit hashes, as in the first order.
- Commit to the branch `claude/qmc-new-arrangements`; do not push to `main`.
- End with a short summary in `docs/STATUS_KO.md` (Korean): which tasks finished, pass or fail of Task 1, and the three
  checks of Task 2.
