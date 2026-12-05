# MDM2–Nutlin QM Benchmark Repository — Checkpoint Log

## Hardware & Validated Engine Split
- Ubuntu 22.04.5 LTS (x86_64), Intel i7-12700 (8P+4E), 32 GiB RAM, `/dev/shm` resized to 22G.
- **CRITICAL ENGINE RULE**:
  1. `Psi4 1.11` is used ONLY for `SAPT0 / def2-SVPD` (validated against PySCF within 0.10 kcal/mol on `4-I`). NEVER use `Psi4 1.11` for `def2-TZVPD` on iodine (has a -2205 kcal/mol ECP basis bug).
  2. `PySCF 2.15.1` (`DF-JKFIT` with `auxbasis="def2-universal-jkfit"`, validated within -0.039 kcal/mol of exact 4c and Jaguar `-568.745 Ha` on `4-I`) + `geomeTRIC 1.1.1` MUST be used for ALL `wB97X-D / def2-TZVPD` tasks (Blocks 3, 4, 5).
- Scratch policy: use `/dev/shm` (RAM) to avoid DRAM-less SATA SSD stalls.

## Completed Blocks (in `~/nutlin_mdm2_qm_repo`)
- [x] **Step 0 (`00_extract_md_pocket_geom.py`)**: Extracted 15–50 ns MD medians (`md_pocket_geometries.csv`).
- [x] **Block 1 (`01_prepare_geometries.py` + `01b_add_his96_h_methoxy.py`)**: Standardized all monomers (`wB97X-D/def2-TZVPD`), assembled **95 dimers** in `structures/dimers/*.xyz` and `dimer_manifest.json` (`NMA_Main`, `NMA_Scan180`, `Rotor_4CH3`, `Trp23_Leu54`, and all 10 substituents in `Full_His96` from `1.pdb`).
- [x] **Block 2 (`02_sapt0_decomposition.py`)**: Completed canonical `SAPT0 / def2-SVPD` across all 95 dimers -> `results_block2_sapt0/SAPT0_Main_Comparison_Table.csv` and `optimal_180_dimers.json`.

## Remaining Blocks to Write Next
- [ ] **Block 3 (`03_dft_bsse_energies.py`)**: Supramolecular `PySCF` `wB97X-D / def2-TZVPD` (`HYB_GGA_XC_WB97X_D`, `DF-JKFIT`) Counterpoise BSSE across `NMA_Main` (`Pocket_MD`, `IsoDist_180`, `NormVdW_092_180`, `Ideal_180_Opt` from `optimal_180_dimers.json`), `C6F5I_Ref`, `Trp23_Leu54`, and all 10 `Full_His96` dimers (~42 dimers total).
- [ ] **Block 4 (`04_qtaim_bader_and_nci.py`)**: Analytical `PySCF` QTAIM Bader topology (across all 4 `NMA` regimes + `C6F5I_Ref` + `Full_His96`; for iodine `Z=53` restore inner 28e core via all-electron scalar-relativistic `sfx2c1e / x2c-TZVPPall` or `Multiwfn` EDF — NO ad-hoc Gaussians, NO Espinosa `E_EML`) + 3D NCI `.cube` (`RDG` & `sign(lambda2)*rho`) for `Pocket_MD`.
- [ ] **Block 5 (`05_methoxy_rotor_and_water.py`)**: Relaxed aryl torsion scan `dE_rot(phi)` (`4-Cl` vs `4-OCH3` vs `2,4-DiOMe` for NMR line-broadening & `-T*dS_tors`) + `SAPT0 / QTAIM` of `Ar-OCH3 ... H2O` complexes.
