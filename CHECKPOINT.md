# MDM2–Nutlin Multi-Level QM & MLIP Benchmark — Checkpoint Log (Final: Blocks 0–7)

## Hardware & Three-Stage Software Split
- Hardware: Ubuntu 22.04.5 LTS, Intel i7-12700 (8P+4E), 32 GiB RAM, NVIDIA GeForce RTX 3050 (6 GiB VRAM).
- **Stage A — Desmond Trajectory Readers (`sch25-4/schprogram/run`)**:
  - Used read-only in `00_extract_md_pocket_geom.py` and `07a_extract_md_his96.py` to extract coordinates from raw Desmond CMS/TRJ trajectories (excluding OPLS5 pseudoatoms/virtual sites).
- **Stage B — Ab Initio QM Environment (`qm_nutlin`, `environment.yml`)**:
  - `Psi4 1.11` ONLY for `SAPT0 / def2-SVPD` (never `def2-TZVPD` on iodine due to Psi4 ECP bug).
  - `PySCF 2.15.1` (`DF-JKFIT` + explicit Chai–Head-Gordon `-D2` dispersion) + `geomeTRIC 1.1.1` for all `wB97X-D / def2-TZVPD` Boys–Bernardi Counterpoise energies, relaxed scans, water optimizations, and analytical QTAIM/NCI (`sfx2c1e / x2c-TZVPPall` all-electron relativistic for iodine `Z=53`).
- **Stage C — Isolated Foundation MLIP Environment (`mlip_bench`, `setup_mlip_env_gpu.sh` + `requirements_mlip.txt`)**:
  - Python 3.11, PyTorch 2.15+cu132, ASE 3.30, `mace-torch 0.3.17`, `aimnet` (`aimnetcentral`).
  - Sequential VRAM-safe evaluation (`float64` for MACE models) across static QM benchmarks (Block 6) and 1,377 live 300 K MD frames (Block 7).

## Completed Pipeline Blocks
- [x] **Step 0 (`00_extract_md_pocket_geom.py`)**: Equilibrium 15–50 ns MD pocket medians (`md_pocket_geometries.csv`).
- [x] **Block 1 (`01_prepare_geometries.py`, `01b_add_his96_h_methoxy.py`)**: Standardized monomers & 95 supramolecular dimers (`dimer_manifest.json`).
- [x] **Block 2 (`02_sapt0_decomposition.py`)**: Canonical `SAPT0 / def2-SVPD` across all 95 dimers (`results_block2_sapt0/`).
- [x] **Block 3 (`03_dft_bsse_energies.py`)**: Counterpoise `wB97X-D / def2-TZVPD` across 42 key dimers (`ALL_42` r = 0.9862, BSSE > 0 on 42/42, `ecp_monB_ghost = 0` on all iodine dimers).
- [x] **Block 4 (`04_qtaim_bader_and_nci.py`)**: Analytical QTAIM Bader topology (77 intermolecular BCPs, all |grad rho| < 1e-10 a.u., H > 0, |V|/G < 1) + 3D NCI `.cube` grids (`results_block4_qtaim_nci/`).
- [x] **Block 5 (`05_methoxy_rotor_and_water.py`)**: Relaxed `4-OCH3` torsion scan & 300 K rotor thermodynamics (5A) + micro-hydration matrix `Ar-X...H2O` with SAPT0, DFT-CP (`Int` & `Bind` with E_def), and QTAIM (5B) (`results_block5_methoxy_water/`).
- [x] **Block 6 (`06a_verify_mlip_env.py`, `06b_run_mlip_energies.py`, `06c_analyze_and_plot_mlip.py`)**: Generational MLIP stress-test (`AIMNet2`, `MACE-OFF23-M/L`, `MACE-OMOL`) on clean Paper #1 unique dimers (N=40), 180-deg scans, `4-OCH3` torsion, and 12 `Ar-X...H2O` complexes (`results_block6_mlip/`).
  - Key finding: `AIMNet2` fails angular sigma-hole damping (MAE 1.25 kcal/mol on halogens); `MACE-OFF23` underestimates damping and fails on `C6F5I` charge-transfer XB; `MACE-OMOL` (`wB97M-V`/OMol25) passes all tests (r = 0.9922, MAE = 0.338 kcal/mol on N=40; angular sigma-hole MAE = 0.031 kcal/mol; hydration MAE = 0.204 kcal/mol).
- [x] **Block 7 (`07a_extract_md_his96.py`, `07b_run_mace_omol_md.py`, `07c_analyze_plot_md_mlip.py`)**: 300 K MD ensemble rescoring with `MACE-OMOL (float64)` across 27 independent trajectories (9 Paper #1 probes x 3 replicates x 51 frames = 1,377 frames, matched 1-to-1 with Thermal MM-GBSA stride 14 on 15–50 ns) for both `Full_His96` and live backbone `NMA` (`results_block7_md_mlip/`).
  - Key finding: Thermal pocket breathing relieves the static 4HG7 steric wall on `4-CF3` and `4-I`, restoring monotonic halogen progression (`4-F` -1.89 -> `4-Cl` -2.93 -> `4-Br` -3.34 -> `4-I` -3.59 kcal/mol on `Full_His96`), proving that His96 imidazole stacking supplies 70–94% of total attraction and confirming live angular sigma-hole modulation (r = -0.553 overall, r = -0.619 at d <= 3.55 A for `4-I`).
