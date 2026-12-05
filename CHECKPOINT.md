# MDM2–Nutlin QM Benchmark Repository — Checkpoint Log

## Environment & Hardware
- OS: Ubuntu Linux 64-bit, Intel i7-12700 (8P+4E, 32 GB RAM, 16 GB `/dev/shm`).
- Engines: Psi4 1.11 (canonical `SAPT0 / def2-SVPD`), PySCF 2.15.1 + geomeTRIC 1.1.1 (`wB97X-D / def2-TZVPD` with DF-JKFIT; bypasses Psi4 1.11 def2-TZVPD I-ECP bug).
- Scratch policy: 100% RAM (`/dev/shm`), zero heavy SSD scratch writes.

## Completed Blocks
- [x] **Step 0 (`00_extract_md_pocket_geom.py`)**: Extracted 15–50 ns equilibrium MD medians across all 7 substituents (21 trajectories, 2106 frames/substituent) -> `md_pocket_geometries.csv`.
- [x] **Block 1 (`01_prepare_geometries.py`)**: Optimized `NMA` (`-248.547413 Ha`) and `C6F5I_Ref` (`-1025.665494 Ha`, `d(C-I) = 2.0720 A`), assembled 92 dimer `.xyz` files (`NMA_Main`, `NMA_Scan180`, `Rotor_4CH3`, `Trp23_Leu54`, `Full_His96` from `1.pdb` / 4HG7) -> `dimer_manifest.json`.
- [ ] **Block 2 (`02_sapt0_decomposition.py`)**: Canonical SAPT0 / def2-SVPD decomposition.
- [ ] **Block 3 (`03_dft_bsse_energies.py`)**: PySCF `wB97X-D / def2-TZVPD` Counterpoise BSSE.
- [ ] **Block 4 (`04_qtaim_bader_and_nci.py`)**: Analytical PySCF QTAIM + 3D NCI `.cube`.
- [ ] **Block 5 (`05_methoxy_rotor_and_water.py`)**: `4-Cl / 4-OCH3 / 2,4-DiOMe` aryl rotor barrier + H2O SAPT0/QTAIM.
