# MDM2–Nutlin QM Benchmark Repository — Checkpoint Log

## Hardware & Validated Engine Split
- Ubuntu 22.04.5 LTS (x86_64), Intel i7-12700 (8P+4E), 32 GiB RAM, `/dev/shm` (16G default, expandable to 22G).
- CRITICAL ENGINE RULE:
  1. Psi4 1.11 ONLY for SAPT0 / def2-SVPD. NEVER use Psi4 1.11 for def2-TZVPD on iodine (-2205 kcal/mol ECP bug).
  2. PySCF 2.15.1 (DF-JKFIT, auxbasis="def2-universal-jkfit") + geomeTRIC 1.1.1 for ALL wB97X-D / def2-TZVPD tasks (Blocks 3, 4, 5).
  3. PySCF LibXC HYB_GGA_XC_WB97X_D omits empirical -D2; add exact Chai & Head-Gordon (2008) pairwise -D2 (s6=1.0, a=6.0, Grimme 2006 Table 1 C6/R0).
- Scratch policy: /dev/shm (RAM) for NMA/Trp23 and fitting Full_His96; automatic [MEM-GUARD] spills only oversized Full_His96 (2x_cderi > free /dev/shm) to ionice -c 3 temp scratch.

## Completed Blocks (~/nutlin_mdm2_qm_repo)
- [x] Step 0 (00_extract_md_pocket_geom.py): 15-50 ns MD medians (md_pocket_geometries.csv).
- [x] Block 1 (01_prepare_geometries.py + 01b_add_his96_h_methoxy.py): Standardized monomers (wB97X-D/def2-TZVPD) & 95 dimers in structures/dimers/*.xyz + dimer_manifest.json.
- [x] Block 2 (02_sapt0_decomposition.py): Canonical SAPT0 / def2-SVPD on all 95 dimers -> results_block2_sapt0/SAPT0_Main_Comparison_Table.csv & optimal_180_dimers.json.
- [x] Block 3 (03_dft_bsse_energies.py): PySCF wB97X-D/def2-TZVPD (DF-JKFIT + CHG-D2) Boys-Bernardi CP BSSE on 42 key dimers -> results_block3_dft_bsse/Merged_SAPT0_vs_DFT_BSSE_42Dimers.csv (r=0.9862, rho=0.9810, MAE=0.577; MD pocket MAE=0.099; BSSE>0 on 42/42, mean +0.145, max +0.473; ecp_monB_ghost=0 on all 7 iodine dimers; NMA_4I_Pocket_MD CP=-0.216 vs SAPT0=-0.167 kcal/mol).

## Remaining Blocks
- [ ] Block 4 (04_qtaim_bader_and_nci.py): Analytical PySCF QTAIM Bader topology (all 42 key dimers; all-electron scalar-relativistic sfx2c1e/x2c-TZVPPall on iodine, NO ad-hoc Gaussians, NO Espinosa E_EML) + 3D NCI .cube grids (RDG & sign(lambda2)*rho).
- [ ] Block 5 (05_methoxy_rotor_and_water.py): Relaxed aryl torsion scan dE_rot(phi) (4-Cl, 4-OCH3, 2,4-DiOMe) + SAPT0/DFT-CP/QTAIM of Ar-OCH3...H2O complexes.
