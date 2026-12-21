# The Role of Halogen Bonding in Nutlin-Series p53–MDM2 Inhibitors

Reproducible Linux computational chemistry pipeline for **Paper The Role of Halogen Bonding in Nutlin-Series p53–MDM2 Inhibitors* (`4-H`, `4-F`, `4-Cl`, `4-Br`, `4-I`, `4-CH3`, `4-CF3`, `4-CN`, `4-OCH3`, plus charge-transfer halogen-bond reference `C6F5I`), combining:
1. **Ab initio supramolecular benchmarks** (`SAPT0/def2-SVPD`, Boys–Bernardi Counterpoise `wB97X-D/def2-TZVPD`, all-electron scalar-relativistic `sfx2c1e/x2c-TZVPPall` QTAIM Bader topology & 3D NCI, relaxed rotor thermodynamics, and explicit micro-hydration `Ar-X...H2O`).
2. **Foundation MLIP generational stress-test** (`AIMNet2`, `MACE-OFF23-Medium/Large`, and `MACE-OMOL` trained on OMol25 `wB97M-V/def2-TZVPD`) across anisotropic sigma-hole angular frustration, Pauli steric walls, and hydration motifs.
3. **300 K MD ensemble quantum rescoring** (`MACE-OMOL`, `float64`) across **1,377 equilibrium conformations** (27 independent 50 ns trajectories, 15–50 ns plateau matched 1:1 to Thermal MM-GBSA frames), decomposing live `Full_His96` binding into direct `His96:C=O` backbone contact (`NMA`) versus imidazole pi-stacking.

## Repository Structure
- `00_extract_md_pocket_geom.py` — Extracts 15–50 ns equilibrium pocket medians from Desmond trajectories.
- `01_prepare_geometries.py`, `01b_add_his96_h_methoxy.py` — Monomer DFT standardization & assembly of 95 dimers (`structures/`, `dimer_manifest.json`).
- `02_sapt0_decomposition.py` — `Psi4 1.11` `SAPT0/def2-SVPD` energy decomposition (`results_block2_sapt0/`).
- `03_dft_bsse_energies.py` — `PySCF 2.15.1` Counterpoise `wB97X-D/def2-TZVPD` + exact CHG-D2 dispersion (`results_block3_dft_bsse/`).
- `04_qtaim_bader_and_nci.py` — Analytical QTAIM critical-point topology (`sfx2c1e` for iodine) & 3D NCI cube generator (`results_block4_qtaim_nci/`).
- `05_methoxy_rotor_and_water.py` — Methoxy conjugation barrier / 300 K rotor entropy & micro-hydration `Ar-X...H2O` (`results_block5_methoxy_water/`).
- `06a_verify_mlip_env.py`, `06b_run_mlip_energies.py`, `06c_analyze_and_plot_mlip.py` — Foundation MLIP stress-test & 600 DPI figures (`results_block6_mlip/`).
- `07a_extract_md_his96.py`, `07b_run_mace_omol_md.py`, `07c_analyze_plot_md_mlip.py` — 300 K MD ensemble extraction & `MACE-OMOL` rescoring (`results_block7_md_mlip/`).

## Reproducing the Environments
- **Quantum Chemistry (`Blocks 1–5`)**:

~~~bash
conda env create -f environment.yml
conda activate qm_nutlin
~~~

- **Foundation MLIPs (`Blocks 6–7`, isolated CUDA/CPU environment)**:

~~~bash
bash setup_mlip_env_gpu.sh
conda activate mlip_bench
~~~

*(Scripts `01` through `06c` run standalone from the coordinates in `structures/` and `results_block5_methoxy_water/`; scripts `00` and `07a` read raw Desmond trajectories via Schrodinger `run`, while `07c` reproduces all statistical tables and figures directly from `results_block7_md_mlip/MD_MACE_OMOL_All_1377Frames.csv`).*
