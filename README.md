# Elasticity versus quantum selection among lozenge tilings

Code and data for the follow-up to *Quantum order by disorder among lozenge tilings*
([cywon-commits/lozenge-quantum-tiling](https://github.com/cywon-commits/lozenge-quantum-tiling), "Paper I").

Question: when the triangular-lattice antiferromagnet relieves frustration by a lattice distortion, which collinear
state (lozenge tiling) survives in a magnetic field: the one chosen by quantum zero-point energy or the one chosen by
elasticity? Three limits are compared: planar acoustic deformation, sites pinned to a substrate, and out-of-plane buckling.

**한국어 요약.** 논문 I(로젠지 타일링의 양자 선택)의 후속 연구입니다. 스핀–격자 결합이 있을 때 자화 계단이 남는 조건을
평면 음향, 사이트 고정, 솟음의 세 극한에서 비교합니다. 연구 계획서와 단계별 결과는
[Claude Doc](https://claude.ai/artifact/Y7Yc9Hk4ESEBbELTGjQPm1)에, 현황 요약은 `docs/STATUS_KO.md`에 있습니다.

## Layout

```
src/          model and algorithms (empty so far; the analysis lives in scripts/)
scripts/      session_2026-12-31.py   all analysis cells of the first session, in the order they ran
              make_qmc_inputs.py      builds the QMC input pickles from data/structures_for_qmc.json
data/         tables and structure definitions (see below); qmc_inputs/ holds the pickles
docs/         work_order_qmc.md (QMC work order), STATUS_KO.md (status, Korean)
figures/ manuscript/ tests/           empty so far
```

## Data files

| file | content |
|---|---|
| `data/elastic_costs_paperI_crystals.csv` | 12 QMC crystals of Paper I: QMC energy, acoustic cost c = E_el/(N g), pinned gain <v>, fold number F, with their bounds |
| `data/strain_order_parameter_paperI_crystals.csv` | bond-orientation fractions f_a, shear order parameter psi, macroscopic strain |
| `data/strain_jumps_by_transition.csv` | shear-strain jump at each step of the staircase |
| `data/joint_points_lswt.json` | Bloch-LSWT energy, c, <v>, F of the shortlisted arrangements used for the joint minimisation of E + g c |
| `data/structures_for_qmc.json` | cells and tilings of the new low-elastic-cost arrangements (M/M_dice = 1/3, 1/6, 3/5) |
| `data/qmc_inputs/*.pkl` | the same structures replicated on a torus, in the format read by `qmc_ckpt.py` of Paper I |

## Reproducing

The scripts read the Paper I repository (lattice code, QMC energies, enumerated tilings):

```bash
git clone https://github.com/cywon-commits/lozenge-quantum-tiling
pip install numpy scipy numba
LOZENGE_REPO=$PWD/lozenge-quantum-tiling python scripts/make_qmc_inputs.py     # QMC inputs
```

`scripts/session_2026-12-31.py` is the record of the interactive session (cells separated by comments). Its paths point to
the session machine (`/home/claude/cywon-commits/lozenge-quantum-tiling`, `$CS_WORKDIR/.cache`); edit them before rerunning.
Splitting it into `src/` modules with tests is still to do.

## Main results so far (S = 1/2; energies in J)

- Acoustic cost as an exact kernel in the disclination charge zeta = z - 4, checked against direct least squares on 12 crystals.
- Proof of <v> <= 1 - M/M_dice for the pinned limit; no violation among 53,868 enumerated tilings (cells up to 48 sites).
- Fold bound F >= (3/2)<|z-4|> >= 2 M/M_dice for the buckled limit.
- Macroscopic strain: area change equal for all tilings, shear strain (4x/3)|psi|.
- With arrangements re-optimised, an M/M_dice = 1/3 crystal with c below the square-dice chord outlasts the 3/5 crystal in the
  acoustic limit (LSWT level). QMC confirmation is the open task: see `docs/work_order_qmc.md`.

License: MIT.
