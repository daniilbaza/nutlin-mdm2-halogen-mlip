# MDM2–Nutlin QM Benchmark Repository — Checkpoint Log

## Hardware & Validated Engine Split
- Ubuntu 22.04.5 LTS (x86_64), Intel i7-12700 (8P+4E), 32 GiB RAM, `/dev/shm` (16G default, expandable to 22G).
- Conda env `qm_nutlin`: `Psi4 1.11` + `PySCF 2.15.1` + `geomeTRIC 1.1.1` + `basis-set-exchange`.
- CRITICAL ENGINE RULE:
  1. `Psi4 1.11` ONLY for `SAPT0 / def2-SVPD`. NEVER use `Psi4 1.11` for `def2-TZVPD` on iodine (-2205 kcal/mol ECP bug).
  2. `PySCF 2.15.1` (`HYB_GGA_XC_WB97X_D` + exact Chai & Head-Gordon 2008 pairwise `-D2`, `DF-JKFIT` with `auxbasis="def2-universal-jkfit"`, `grids.level=4`) + `geomeTRIC 1.1.1` for ALL `wB97X-D / def2-TZVPD` tasks.
  3. All-electron iodine (`Z=53`, `ecp=None`) for QTAIM: scalar-relativistic `sfx2c1e` with `I: x2c-TZVPPall` (via `basis-set-exchange`) + `light: def2-TZVPD` and DF `I: aug_etb(beta=1.8)` + `light: def2-universal-jkfit`.
- Scratch policy: `/dev/shm` (RAM) for small/medium systems; automatic `[MEM-GUARD]` checks exact `2x_cderi * 1.15` vs free `/dev/shm` and spills oversized systems to temporary `ionice -c 3` scratch cleaned strictly by the parent process.

## Completed Blocks (`~/nutlin_mdm2_qm_repo`)
- [x] **Step 0 (`00_extract_md_pocket_geom.py`)**: 15–50 ns MD medians (`md_pocket_geometries.csv`).
- [x] **Block 1 (`01_prepare_geometries.py` + `01b_add_his96_h_methoxy.py`)**: Standardized monomers (`wB97X-D/def2-TZVPD`) & 95 dimers in `structures/dimers/*.xyz` + `dimer_manifest.json`.
- [x] **Block 2 (`02_sapt0_decomposition.py`)**: Canonical `SAPT0 / def2-SVPD` on all 95 dimers -> `results_block2_sapt0/SAPT0_Main_Comparison_Table.csv` & `optimal_180_dimers.json`.
- [x] **Block 3 (`03_dft_bsse_energies.py`)**: `PySCF` `wB97X-D/def2-TZVPD` (`DF-JKFIT` + `CHG-D2`) Boys–Bernardi CP BSSE on 42 key dimers -> `results_block3_dft_bsse/Merged_SAPT0_vs_DFT_BSSE_42Dimers.csv` (`r=0.9862`, `rho=0.9810`, `MAE=0.577`, MD pocket `MAE=0.099`, `BSSE>0` on 42/42, `ecp_monB_ghost=0` on all 7 iodine dimers).
- [x] **Block 4 (`04_qtaim_bader_and_nci.py`)**: Analytical `PySCF` QTAIM Bader topology on all 42 key dimers (41 unique; 7/7 iodine dimers strictly AE `sfx2c1e/x2c-TZVPPall`, `max_ecp=0`; 77/77 intermolecular `(3,-1)` BCPs, `max|grad rho|=8.35e-11 a.u.`, `max|dE vs B3|=1.00e-8 Ha` on 35 non-I dimers; all 77 BCPs strictly closed-shell `H>0`, `|V|/G <= 0.9131`, NO Espinosa `E_EML`) + 11 pairs of 3D NCI `.cube` files (`results_block4_qtaim_nci/nci_cubes/`).

## Remaining Block
- [ ] **Block 5 (`05_methoxy_rotor_and_water.py`)**:
  1. Relaxed torsion scan `dE_rot(phi)` (`4-Cl`, `4-OCH3`, `2,4-DiOMe`) at `wB97X-D/def2-TZVPD` (`PySCF` + `geomeTRIC`) for rotational barriers, `-T*dS_tors`, and NMR line-broadening analysis.
  2. Hydration / water-bridge complexes (`Ar-OCH3...H2O`, `2,4-DiOMe...H2O`, and `4-Cl...H2O` control): geometry optimization (`PySCF` `wB97X-D/def2-TZVPD` + `geomeTRIC`) + `SAPT0/def2-SVPD` (`Psi4`) + `DFT-CP BSSE` (`PySCF` + `CHG-D2`) + analytical `QTAIM` (`PySCF`).
