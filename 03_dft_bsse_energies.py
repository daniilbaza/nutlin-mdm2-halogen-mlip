#!/usr/bin/env python3
"""
Block 3: Supramolecular wB97X-D / def2-TZVPD Counterpoise BSSE (Boys-Bernardi)
across all 42 key benchmark dimers using PySCF 2.15.1 (DF-JKFIT).

Validated Engine & Method Policy (CHECKPOINT.md):
- Strictly uses PySCF 2.15.1 with DF-JKFIT (auxbasis='def2-universal-jkfit') to avoid
  the Psi4 1.11 ECP-28 basis bug on iodine (-2205 kcal/mol in def2-TZVPD).
- Electronic functional: LibXC HYB_GGA_XC_WB97X_D (grids.level=4, conv_tol=1e-8).
- Dispersion correction: Exact Chai & Head-Gordon (2008) damped atom-pairwise -D2 term
  (s6=1.0, a=6.0, Grimme 2006 Table 1 C6 & R0), because PySCF's LibXC functional omits
  the empirical pairwise -D2 contribution.
- Boys-Bernardi Counterpoise BSSE with explicit ghost atoms ('X-<El>') and explicit
  basis/auxbasis/ECP dictionaries (strictly Z=0 and zero ECP on ghost iodine 'X-I').
- Runtime invariants verified on every dimer:
  overlap S(ghost) == S(dimer), nelec(ghost) == nelec(iso), Enuc(ghost) == Enuc(iso),
  and len(ecpbas) == 0 on ghost-iodine monomer B.
- Reuses dimer DF 3-center integrals (_cderi and _rsh_df) across AB, A+ghB, and B+ghA
  (3x integral speedup, mathematically exact) and caches exact-coordinate isolated
  monomers plus every dimer result atomically to .json.
- Scratch policy: strictly /dev/shm (RAM) whenever exact 2x DF tensor (Coulomb + LR)
  fits in free /dev/shm; automatic safety guard spills ONLY oversized Full_His96 dimers
  whose 2x DF tensor physically exceeds free /dev/shm to ionice-throttled local scratch
  (wiped immediately after each dimer).
"""
import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

# Exact CODATA 2018 conversion constants
KCAL_PER_HA = 627.5094740631
JNM6_TO_HA_ANG6 = 1000.0 / 2625.4996394799

# Grimme 2006 (J. Comput. Chem. 27, 1787-1799, Table 1) atomic C6 (J nm^6 / mol) and R0 (Angstrom)
# Used verbatim in Chai & Head-Gordon (PCCP 2008, 10, 6615-6620) wB97X-D (s6=1.0, a=6.0)
GRIMME_D2_C6 = {
    "H":  0.14,
    "C":  1.75,
    "N":  1.23,
    "O":  0.70,
    "F":  0.75,
    "Cl": 5.07,
    "Br": 12.47,
    "I":  31.50,
}
GRIMME_D2_R0 = {
    "H":  1.001,
    "C":  1.452,
    "N":  1.397,
    "O":  1.342,
    "F":  1.287,
    "Cl": 1.639,
    "Br": 1.749,
    "I":  1.892,
}

BASIS_NAME = "def2-tzvpd"
AUXBASIS_NAME = "def2-universal-jkfit"
XC_NAME = "HYB_GGA_XC_WB97X_D"
ECP_ELEMENTS = {"I"}  # def2-ECP (28 core electrons) applies only to Z >= 37 (iodine)
GRIDS_LEVEL = 4
SCF_CONV_TOL = 1e-8
SCF_MAX_CYCLE = 150

BASE_DIR = Path(__file__).resolve().parent
BLOCK2_DIR = BASE_DIR / "results_block2_sapt0"
OUT_DIR = BASE_DIR / "results_block3_dft_bsse"
DIMER_CACHE_DIR = OUT_DIR / "cache"
MONO_CACHE_DIR = OUT_DIR / "monomer_cache"
LOG_DIR = OUT_DIR / "logs"

RAM_SCRATCH_ROOT = Path("/dev/shm/pyscf_nutlin_block3")
MONOMER_DM_DIR = RAM_SCRATCH_ROOT / "monomer_dm"
DISK_FALLBACK_ROOT = BASE_DIR / "scratch_block3_large"


# ---------------------------------------------------------------------------
# Geometry, Hashing & Chai-Head-Gordon Dispersion Helpers
# ---------------------------------------------------------------------------
def read_xyz_atoms(xyz_path):
    lines = Path(xyz_path).read_text(encoding="utf-8").splitlines()
    atoms = []
    for ln in lines[2:]:
        s = ln.strip()
        if not s:
            continue
        p = s.split()
        atoms.append((p[0], float(p[1]), float(p[2]), float(p[3])))
    return atoms


def atoms_hash(atoms, tag=""):
    payload = [tag] + [f"{el}:{x:.6f},{y:.6f},{z:.6f}" for el, x, y, z in atoms]
    return hashlib.sha256("\n".join(payload).encode("utf-8")).hexdigest()[:20]


def chg_d2_intermolecular_ha(mon_a, mon_b, s6=1.0, a=6.0):
    """Exact Chai & Head-Gordon (2008) wB97X-D intermolecular dispersion (Hartree).
    Ghost atoms have C6=0, so pairwise empirical dispersion carries zero BSSE."""
    e_disp = 0.0
    pa = np.array([[x, y, z] for _, x, y, z in mon_a], dtype=np.float64)
    pb = np.array([[x, y, z] for _, x, y, z in mon_b], dtype=np.float64)
    for i, (el_i, _, _, _) in enumerate(mon_a):
        c6_i = GRIMME_D2_C6[el_i]
        r0_i = GRIMME_D2_R0[el_i]
        dists = np.linalg.norm(pb - pa[i], axis=1)
        for j, (el_j, _, _, _) in enumerate(mon_b):
            rij = float(dists[j])
            c6_ij = np.sqrt(c6_i * GRIMME_D2_C6[el_j]) * JNM6_TO_HA_ANG6
            rr_ij = r0_i + GRIMME_D2_R0[el_j]
            fdamp = 1.0 / (1.0 + a * (rij / rr_ij) ** (-12.0))
            e_disp -= s6 * (c6_ij / (rij ** 6)) * fdamp
    return float(e_disp)


def atomic_write_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Isolated PySCF Worker Subprocess
# ---------------------------------------------------------------------------
def run_single_worker(cfg_json):
    cfg = json.loads(cfg_json)
    threads = int(cfg["threads"])
    max_mem_mb = int(cfg["max_memory_mb"])
    scratch_dir = Path(cfg["scratch_dir"])
    scratch_dir.mkdir(parents=True, exist_ok=True)

    # Bind scratch and thread count BEFORE importing PySCF
    os.environ["PYSCF_TMPDIR"] = str(scratch_dir)
    os.environ["TMPDIR"] = str(scratch_dir)
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)

    from pyscf import df, dft, gto, lib

    lib.num_threads(threads)
    lib.param.TMPDIR = str(scratch_dir)

    t0 = time.time()
    log_path = Path(cfg["log_file"])
    mon_a = [tuple(x) for x in cfg["mon_a"]]
    mon_b = [tuple(x) for x in cfg["mon_b"]]
    hash_a = cfg["hash_a"]
    hash_b = cfg["hash_b"]
    mono_cache_dir = Path(cfg["mono_cache_dir"])
    mono_dm_dir = Path(cfg["mono_dm_dir"])
    mono_dm_dir.mkdir(parents=True, exist_ok=True)

    def build_monomer_mol(real_atoms):
        atom_spec = [(el, (x, y, z)) for el, x, y, z in real_atoms]
        real_els = sorted({el for el, _, _, _ in real_atoms})
        basis_dict = {el: BASIS_NAME for el in real_els}
        aux_dict = {el: AUXBASIS_NAME for el in real_els}
        ecp_dict = {el: BASIS_NAME for el in real_els if el in ECP_ELEMENTS}
        mol = gto.M(
            atom=atom_spec,
            basis=basis_dict,
            ecp=ecp_dict,
            charge=0,
            spin=0,
            unit="Angstrom",
            symmetry=False,
            cart=False,
            max_memory=max_mem_mb,
            verbose=3,
            output=str(log_path),
        )
        return mol, aux_dict

    def build_dimer_mol(mon_a_atoms, mon_b_atoms, ghost_a=False, ghost_b=False):
        """Preserve exact [mon_a..., mon_b...] atom ordering so AO indices match
        1-to-1 across AB, A+ghB, and B+ghA; attach ECP strictly to real heavy atoms."""
        atom_spec = []
        real_els = set()
        ghost_els = set()
        for el, x, y, z in mon_a_atoms:
            if ghost_a:
                atom_spec.append((f"X-{el}", (x, y, z)))
                ghost_els.add(el)
            else:
                atom_spec.append((el, (x, y, z)))
                real_els.add(el)
        for el, x, y, z in mon_b_atoms:
            if ghost_b:
                atom_spec.append((f"X-{el}", (x, y, z)))
                ghost_els.add(el)
            else:
                atom_spec.append((el, (x, y, z)))
                real_els.add(el)

        basis_dict = {el: BASIS_NAME for el in sorted(real_els)}
        aux_dict = {el: AUXBASIS_NAME for el in sorted(real_els)}
        for el in sorted(ghost_els):
            basis_dict[f"X-{el}"] = gto.basis.load(BASIS_NAME, el)
            aux_dict[f"X-{el}"] = gto.basis.load(AUXBASIS_NAME, el)

        ecp_dict = {el: BASIS_NAME for el in sorted(real_els) if el in ECP_ELEMENTS}
        mol = gto.M(
            atom=atom_spec,
            basis=basis_dict,
            ecp=ecp_dict,
            charge=0,
            spin=0,
            unit="Angstrom",
            symmetry=False,
            cart=False,
            max_memory=max_mem_mb,
            verbose=3,
            output=str(log_path),
        )
        return mol, aux_dict

    def make_rks(mol, aux_dict, shared_df=None):
        mf = dft.RKS(mol).density_fit(auxbasis=aux_dict)
        mf.xc = XC_NAME
        mf.grids.level = GRIDS_LEVEL
        mf.conv_tol = SCF_CONV_TOL
        mf.max_cycle = SCF_MAX_CYCLE
        mf.max_memory = mol.max_memory
        if shared_df is not None:
            mf.with_df = shared_df
        else:
            mf.with_df.max_memory = mol.max_memory
        return mf

    def solve_scf(mf, dm0=None, label="SCF"):
        e_tot = mf.kernel(dm0=dm0)
        if not mf.converged:
            dm_last = mf.make_rdm1()
            mf.level_shift = 0.25
            mf.damp = 0.2
            mf.diis_space = 12
            mf.max_cycle = 120
            mf.kernel(dm0=dm_last)
            dm_last = mf.make_rdm1()
            mf.level_shift = 0.0
            mf.damp = 0.0
            mf.max_cycle = 120
            e_tot = mf.kernel(dm0=dm_last)
        if not mf.converged:
            dm_last = mf.make_rdm1()
            mf_nr = mf.newton()
            mf_nr.conv_tol = SCF_CONV_TOL
            e_tot = mf_nr.kernel(dm0=dm_last)
            if not mf_nr.converged:
                raise RuntimeError(f"SCF failed to converge for {cfg['dimer_id']} ({label})")
            return float(e_tot), mf_nr.make_rdm1()
        return float(e_tot), mf.make_rdm1()

    def get_isolated_monomer(mon_atoms, m_hash, m_label):
        m_json = mono_cache_dir / f"{m_hash}.json"
        m_dm_file = mono_dm_dir / f"{m_hash}.npy"
        mol_m, aux_m = build_monomer_mol(mon_atoms)
        if m_json.exists():
            info = json.loads(m_json.read_text(encoding="utf-8"))
            dm_m = np.load(m_dm_file) if m_dm_file.exists() else None
            if dm_m is not None and dm_m.shape != (mol_m.nao, mol_m.nao):
                dm_m = None
            return mol_m, float(info["E_elec_Ha"]), dm_m, True

        mf_m = make_rks(mol_m, aux_m)
        e_m, dm_m = solve_scf(mf_m, dm0=None, label=m_label)
        info = {
            "monomer_hash": m_hash,
            "n_atoms": len(mon_atoms),
            "nelectron": int(mol_m.nelectron),
            "nao": int(mol_m.nao),
            "n_ecpbas": int(len(mol_m._ecpbas)),
            "E_elec_Ha": float(e_m),
        }
        atomic_write_json(m_json, info)
        try:
            tmp_dm = m_dm_file.with_name(f"{m_hash}.{os.getpid()}.tmp.npy")
            np.save(tmp_dm, dm_m)
            os.replace(tmp_dm, m_dm_file)
        except OSError:
            pass
        mf_m.with_df.reset()
        del mf_m
        gc.collect()
        return mol_m, float(e_m), dm_m, False

    mf_ab = mf_a_gh = mf_b_gh = None
    try:
        # 1. Isolated monomers E_A^A and E_B^B
        mol_a, e_a_iso, dm_a, a_cached = get_isolated_monomer(mon_a, hash_a, "MonA_iso")
        mol_b, e_b_iso, dm_b, b_cached = get_isolated_monomer(mon_b, hash_b, "MonB_iso")

        # 2. Dimer and ghost-basis Mole objects
        mol_ab, aux_ab = build_dimer_mol(mon_a, mon_b, ghost_a=False, ghost_b=False)
        mol_a_gh, aux_a_gh = build_dimer_mol(mon_a, mon_b, ghost_a=False, ghost_b=True)
        mol_b_gh, aux_b_gh = build_dimer_mol(mon_a, mon_b, ghost_a=True, ghost_b=False)

        # 3. Mathematical invariants for Boys-Bernardi CP & shared DF reuse
        nao_a = mol_a.nao
        nao_b = mol_b.nao
        nao_ab = mol_ab.nao
        assert nao_a + nao_b == nao_ab, f"AO count mismatch: {nao_a}+{nao_b} != {nao_ab}"
        assert mol_a_gh.nao == nao_ab and mol_b_gh.nao == nao_ab, "Ghost AO count mismatch"
        assert mol_a_gh.nelectron == mol_a.nelectron, "Ghost A+ghB electron count mismatch"
        assert mol_b_gh.nelectron == mol_b.nelectron, "Ghost B+ghA electron count mismatch"
        assert abs(mol_a_gh.energy_nuc() - mol_a.energy_nuc()) < 1e-11, "Ghost B added nuclear charge!"
        assert abs(mol_b_gh.energy_nuc() - mol_b.energy_nuc()) < 1e-11, "Ghost A added nuclear charge!"
        assert len(mol_a_gh._ecpbas) == len(mol_a._ecpbas), "ECP mismatch on A+ghB"
        assert len(mol_b_gh._ecpbas) == len(mol_b._ecpbas), "ECP leaked onto ghost A (X-I)!"

        s_ab = mol_ab.intor("int1e_ovlp")
        assert np.allclose(mol_a_gh.intor("int1e_ovlp"), s_ab, atol=1e-12), "Overlap mismatch AB vs A+ghB"
        assert np.allclose(mol_b_gh.intor("int1e_ovlp"), s_ab, atol=1e-12), "Overlap mismatch AB vs B+ghA"
        del s_ab

        auxmol = df.addons.make_auxmol(mol_ab, aux_ab)
        naux_ab = int(auxmol.nao)
        est_2x_cderi_gb = 2.0 * naux_ab * (nao_ab * (nao_ab + 1) // 2) * 8.0 / (1024.0 ** 3)
        del auxmol

        # Superposition of converged monomer densities as initial guess (cuts SCF cycles ~2x)
        dm0_ab = dm0_a_gh = dm0_b_gh = None
        if dm_a is not None:
            dm0_a_gh = np.zeros((nao_ab, nao_ab), dtype=np.float64)
            dm0_a_gh[:nao_a, :nao_a] = dm_a
        if dm_b is not None:
            dm0_b_gh = np.zeros((nao_ab, nao_ab), dtype=np.float64)
            dm0_b_gh[nao_a:, nao_a:] = dm_b
        if dm_a is not None and dm_b is not None:
            dm0_ab = np.zeros((nao_ab, nao_ab), dtype=np.float64)
            dm0_ab[:nao_a, :nao_a] = dm_a
            dm0_ab[nao_a:, nao_a:] = dm_b

        # 4. Dimer AB SCF (builds Coulomb + LR-RSH _cderi ONCE in scratch_dir)
        mf_ab = make_rks(mol_ab, aux_ab)
        if cfg.get("force_outcore_cderi", False):
            mf_ab.with_df._cderi_to_save = str(scratch_dir / "cderi_coul.h5")
        e_ab, _ = solve_scf(mf_ab, dm0=dm0_ab, label="Dimer_AB")

        # 5. Monomer A + Ghost B reusing identical dimer DF tensors
        mf_a_gh = make_rks(mol_a_gh, aux_a_gh, shared_df=mf_ab.with_df)
        e_a_gh, _ = solve_scf(mf_a_gh, dm0=dm0_a_gh, label="MonA_ghostB")

        # 6. Monomer B + Ghost A reusing identical dimer DF tensors
        mf_b_gh = make_rks(mol_b_gh, aux_b_gh, shared_df=mf_ab.with_df)
        e_b_gh, _ = solve_scf(mf_b_gh, dm0=dm0_b_gh, label="MonB_ghostA")

        # 7. Exact Chai & Head-Gordon (2008) intermolecular -D2 dispersion
        de_disp_ha = chg_d2_intermolecular_ha(mon_a, mon_b)

        # 8. Boys-Bernardi Counterpoise BSSE energies
        de_elec_raw_ha = e_ab - (e_a_iso + e_b_iso)
        de_elec_cp_ha = e_ab - (e_a_gh + e_b_gh)
        bsse_ha = de_elec_cp_ha - de_elec_raw_ha

        de_raw_total_ha = de_elec_raw_ha + de_disp_ha
        de_cp_total_ha = de_elec_cp_ha + de_disp_ha

        res = {
            "dimer_id": cfg["dimer_id"],
            "geom_hash": cfg["geom_hash"],
            "engine": "PySCF_DF_JKFIT",
            "xc": XC_NAME,
            "dispersion": "Chai_HeadGordon_2008_D2_s6=1.0_a=6.0",
            "basis": BASIS_NAME,
            "auxbasis": AUXBASIS_NAME,
            "grids_level": GRIDS_LEVEL,
            "conv_tol": SCF_CONV_TOL,
            "n_atoms": len(mon_a) + len(mon_b),
            "nao_dimer": int(nao_ab),
            "naux_dimer": int(naux_ab),
            "est_2x_cderi_GB": round(est_2x_cderi_gb, 2),
            "ecp_monA": int(len(mol_a._ecpbas)),
            "ecp_monB_ghost": int(len(mol_b_gh._ecpbas)),
            "scratch_mode": cfg["scratch_mode"],
            "E_AB_elec_Ha": float(e_ab),
            "E_A_iso_elec_Ha": float(e_a_iso),
            "E_B_iso_elec_Ha": float(e_b_iso),
            "E_A_ghost_elec_Ha": float(e_a_gh),
            "E_B_ghost_elec_Ha": float(e_b_gh),
            "dE_disp_CHG_Ha": float(de_disp_ha),
            "DFT_Elec_Raw_kcal": float(de_elec_raw_ha * KCAL_PER_HA),
            "DFT_Elec_CP_kcal": float(de_elec_cp_ha * KCAL_PER_HA),
            "DFT_Disp_CHG_kcal": float(de_disp_ha * KCAL_PER_HA),
            "DFT_Raw_kcal": float(de_raw_total_ha * KCAL_PER_HA),
            "BSSE_kcal": float(bsse_ha * KCAL_PER_HA),
            "DFT_CP_kcal": float(de_cp_total_ha * KCAL_PER_HA),
            "monA_cached": bool(a_cached),
            "monB_cached": bool(b_cached),
            "elapsed_sec": round(time.time() - t0, 2),
        }
        atomic_write_json(cfg["json_out"], res)
    finally:
        if mf_ab is not None:
            try:
                mf_ab.with_df.reset()
            except Exception:
                pass
        del mf_a_gh, mf_b_gh, mf_ab
        gc.collect()


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def select_42_key_dimers(manifest, opt_180_map):
    """Build exact 42-row target list matching SAPT0_Main_Comparison_Table.csv."""
    by_id = {r["dimer_id"]: r for r in manifest}
    selected = []

    for rec in manifest:
        if rec["series"] in ("NMA_Main", "Trp23_Leu54", "Full_His96"):
            selected.append(dict(rec))

    for sub, info in opt_180_map.items():
        did = info["dimer_id"]
        if did not in by_id:
            raise KeyError(f"Optimal 180 dimer '{did}' for '{sub}' not found in dimer_manifest.json")
        rec = dict(by_id[did])
        rec["regime"] = "Ideal_180_Opt"
        rec["series"] = "NMA_Main"
        selected.append(rec)

    return selected


def estimate_2x_cderi_gb_quick(mon_a, mon_b):
    """Fast (<20 ms) exact PySCF nao/naux calculation to verify /dev/shm headroom."""
    from pyscf import df, gto

    atom_spec = [(el, (x, y, z)) for el, x, y, z in (mon_a + mon_b)]
    els = sorted({el for el, _, _, _ in (mon_a + mon_b)})
    ecp_dict = {el: BASIS_NAME for el in els if el in ECP_ELEMENTS}
    mol = gto.M(
        atom=atom_spec,
        basis=BASIS_NAME,
        ecp=ecp_dict,
        charge=0,
        spin=0,
        unit="Angstrom",
        symmetry=False,
        cart=False,
        verbose=0,
    )
    auxmol = df.addons.make_auxmol(mol, AUXBASIS_NAME)
    nao = int(mol.nao)
    naux = int(auxmol.nao)
    est_gb = 2.0 * naux * (nao * (nao + 1) // 2) * 8.0 / (1024.0 ** 3)
    return nao, naux, est_gb


def execute_dimer_task(task, threads, max_memory_mb, scratch_root, scratch_mode, force_outcore=False, use_idle_io=False):
    cache_file = DIMER_CACHE_DIR / f"{task['primary_id']}.json"
    if cache_file.exists():
        return task, json.loads(cache_file.read_text(encoding="utf-8")), True

    scratch_dir = scratch_root / f"w_{task['primary_id']}_{os.getpid()}"
    cfg = {
        "dimer_id": task["primary_id"],
        "geom_hash": task["geom_hash"],
        "mon_a": task["mon_a"],
        "mon_b": task["mon_b"],
        "hash_a": task["hash_a"],
        "hash_b": task["hash_b"],
        "threads": threads,
        "max_memory_mb": max_memory_mb,
        "scratch_dir": str(scratch_dir),
        "scratch_mode": scratch_mode,
        "force_outcore_cderi": force_outcore,
        "mono_cache_dir": str(MONO_CACHE_DIR),
        "mono_dm_dir": str(MONOMER_DM_DIR),
        "log_file": str(LOG_DIR / f"{task['primary_id']}.log"),
        "json_out": str(cache_file),
    }

    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", json.dumps(cfg)]
    if use_idle_io and shutil.which("ionice"):
        cmd = ["ionice", "-c", "3"] + cmd

    proc = subprocess.run(cmd, capture_output=True, text=True)
    shutil.rmtree(scratch_dir, ignore_errors=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"DFT-BSSE failed on {task['primary_id']}:\n"
            f"STDOUT:\n{proc.stdout[-1200:]}\nSTDERR:\n{proc.stderr[-4000:]}"
        )
    return task, json.loads(cache_file.read_text(encoding="utf-8")), False


def main():
    t_start = time.time()
    for d in (OUT_DIR, DIMER_CACHE_DIR, MONO_CACHE_DIR, LOG_DIR, RAM_SCRATCH_ROOT, MONOMER_DM_DIR):
        d.mkdir(parents=True, exist_ok=True)
    os.environ["PYSCF_TMPDIR"] = str(RAM_SCRATCH_ROOT)
    os.environ["TMPDIR"] = str(RAM_SCRATCH_ROOT)

    manifest_path = BASE_DIR / "dimer_manifest.json"
    opt180_path = BLOCK2_DIR / "optimal_180_dimers.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing {manifest_path}")
    if not opt180_path.exists():
        raise FileNotFoundError(f"Missing {opt180_path} (run Block 2 first)")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    opt_180_map = json.loads(opt180_path.read_text(encoding="utf-8"))
    selected_rows = select_42_key_dimers(manifest, opt_180_map)

    # Deduplicate identical dimer geometries (e.g. NMA_4Cl_NormVdW092_180 == NMA_4Cl_Scan180_092)
    unique_tasks = {}
    for rec in selected_rows:
        atoms = read_xyz_atoms(BASE_DIR / rec["xyz_file"])
        n_a = int(rec["n_monA"])
        mon_a = atoms[:n_a]
        mon_b = atoms[n_a:]
        h_a = atoms_hash(mon_a, tag=f"{BASIS_NAME}|{AUXBASIS_NAME}|{XC_NAME}|L{GRIDS_LEVEL}")
        h_b = atoms_hash(mon_b, tag=f"{BASIS_NAME}|{AUXBASIS_NAME}|{XC_NAME}|L{GRIDS_LEVEL}")
        g_hash = atoms_hash(mon_a + mon_b, tag=f"nA={n_a}|{BASIS_NAME}|{AUXBASIS_NAME}|{XC_NAME}|L{GRIDS_LEVEL}")
        rec["geom_hash"] = g_hash
        if g_hash not in unique_tasks:
            unique_tasks[g_hash] = {
                "geom_hash": g_hash,
                "primary_id": rec["dimer_id"],
                "alias_ids": [rec["dimer_id"]],
                "series": rec["series"],
                "substituent": rec["substituent"],
                "regime": rec["regime"],
                "mon_a": mon_a,
                "mon_b": mon_b,
                "hash_a": h_a,
                "hash_b": h_b,
            }
        else:
            unique_tasks[g_hash]["alias_ids"].append(rec["dimer_id"])

    # Order Phase A by regime first so concurrent workers hit distinct substituents -> max monomer cache reuse
    regime_rank = {"Pocket_MD": 0, "Ref_180_CT": 1, "IsoDist_180": 2, "NormVdW_092_180": 3, "Ideal_180_Opt": 4, "Trp23_MD": 5}
    phase_a_tasks = sorted(
        [t for t in unique_tasks.values() if t["series"] != "Full_His96"],
        key=lambda t: (regime_rank.get(t["regime"], 9), t["substituent"]),
    )
    phase_b_tasks = [t for t in unique_tasks.values() if t["series"] == "Full_His96"]
    n_unique = len(phase_a_tasks) + len(phase_b_tasks)

    shm_free_gb = shutil.disk_usage("/dev/shm").free / (1024.0 ** 3)
    print(
        f"=== BLOCK 3: PySCF wB97X-D / def2-TZVPD (DF-JKFIT + CHG-D2) Counterpoise BSSE ===\n"
        f"  Target rows : {len(selected_rows)} dimers ({n_unique} unique geometries)\n"
        f"  /dev/shm    : {shm_free_gb:.2f} GiB free\n"
        f"  Phase A     : {len(phase_a_tasks)} NMA/Trp23 dimers (2 workers x 4 threads, strictly /dev/shm)\n"
        f"  Phase B     : {len(phase_b_tasks)} Full_His96 dimers (1 worker x 8 threads, /dev/shm with auto-guard)",
        flush=True,
    )

    results_by_hash = {}
    done_cnt = 0

    def sync_aliases(task, res):
        for aid in task["alias_ids"]:
            af = DIMER_CACHE_DIR / f"{aid}.json"
            if not af.exists():
                aliased = dict(res)
                aliased["dimer_id"] = aid
                aliased["reused_from"] = task["primary_id"]
                atomic_write_json(af, aliased)

    def print_progress(task, res, cached):
        nonlocal done_cnt
        done_cnt += 1
        tag = "CACHE" if cached else f"{res['elapsed_sec']:5.1f}s"
        alias_note = f" (+alias {len(task['alias_ids'])-1})" if len(task["alias_ids"]) > 1 else ""
        print(
            f"  [{done_cnt:02d}/{n_unique}] {task['primary_id']:24s} ({tag}) | "
            f"CP={res['DFT_CP_kcal']:+6.2f} | Raw={res['DFT_Raw_kcal']:+6.2f} | "
            f"BSSE={res['BSSE_kcal']:+5.2f} | Disp={res['DFT_Disp_CHG_kcal']:+6.2f} | "
            f"nao={res['nao_dimer']:4d} [{res['scratch_mode']}]{alias_note}",
            flush=True,
        )

    # Phase A: NMA_Main, Ideal_180_Opt, C6F5I_Ref, Trp23_Leu54
    pool = ThreadPoolExecutor(max_workers=2)
    try:
        futs = [
            pool.submit(
                execute_dimer_task,
                t,
                4,
                5000,
                RAM_SCRATCH_ROOT,
                "RAM:/dev/shm",
                False,
                False,
            )
            for t in phase_a_tasks
        ]
        for fut in as_completed(futs):
            t, res, cached = fut.result()
            results_by_hash[t["geom_hash"]] = res
            sync_aliases(t, res)
            print_progress(t, res, cached)
    except Exception:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)

    # Phase B: Full_His96 (10 complexes, 44-52 atoms), strictly 1 worker x 8 threads
    print("\n--- Phase B: Full_His96 (10 complexes, 1 worker x 8 threads) ---", flush=True)
    for t in phase_b_tasks:
        cache_file = DIMER_CACHE_DIR / f"{t['primary_id']}.json"
        if cache_file.exists():
            res = json.loads(cache_file.read_text(encoding="utf-8"))
            results_by_hash[t["geom_hash"]] = res
            sync_aliases(t, res)
            print_progress(t, res, True)
            continue

        nao, naux, est_2x_gb = estimate_2x_cderi_gb_quick(t["mon_a"], t["mon_b"])
        cur_shm_free = shutil.disk_usage("/dev/shm").free / (1024.0 ** 3)
        if est_2x_gb <= cur_shm_free - 2.0:
            s_root = RAM_SCRATCH_ROOT
            s_mode = "RAM:/dev/shm"
            use_idle = False
        else:
            DISK_FALLBACK_ROOT.mkdir(parents=True, exist_ok=True)
            s_root = DISK_FALLBACK_ROOT
            s_mode = "DISK:ionice"
            use_idle = True
            print(
                f"  [MEM-GUARD] {t['primary_id']}: exact 2x_cderi={est_2x_gb:.2f} GiB > "
                f"free /dev/shm ({cur_shm_free:.2f} GiB) -> temporary ionice local scratch (auto-wiped)",
                flush=True,
            )

        print(
            f"  [START ] {t['primary_id']:24s} | nao={nao}, naux={naux}, "
            f"2x_cderi={est_2x_gb:.2f} GiB | scratch={s_mode}...",
            flush=True,
        )
        t, res, cached = execute_dimer_task(
            t,
            threads=8,
            max_memory_mb=4000,
            scratch_root=s_root,
            scratch_mode=s_mode,
            force_outcore=True,
            use_idle_io=use_idle,
        )
        results_by_hash[t["geom_hash"]] = res
        sync_aliases(t, res)
        print_progress(t, res, cached)

    shutil.rmtree(RAM_SCRATCH_ROOT, ignore_errors=True)
    shutil.rmtree(DISK_FALLBACK_ROOT, ignore_errors=True)

    # Assemble 42-row DFT-BSSE table
    rows = []
    for rec in selected_rows:
        res = results_by_hash[rec["geom_hash"]]
        rows.append({
            "dimer_id": rec["dimer_id"],
            "series": rec["series"],
            "substituent": rec["substituent"],
            "regime": rec["regime"],
            "d_axis_A": rec["d_axis_A"],
            "theta1_deg": rec["theta1_deg"],
            "theta2_deg": rec["theta2_deg"],
            "min_inter_A": rec["min_inter_A"],
            "vdw_factor": rec.get("vdw_factor", np.nan),
            "n_atoms": res["n_atoms"],
            "nao_dimer": res["nao_dimer"],
            "naux_dimer": res["naux_dimer"],
            "ecp_monA": res["ecp_monA"],
            "ecp_monB_ghost": res["ecp_monB_ghost"],
            "E_AB_elec_Ha": round(res["E_AB_elec_Ha"], 8),
            "E_A_iso_elec_Ha": round(res["E_A_iso_elec_Ha"], 8),
            "E_B_iso_elec_Ha": round(res["E_B_iso_elec_Ha"], 8),
            "E_A_ghost_elec_Ha": round(res["E_A_ghost_elec_Ha"], 8),
            "E_B_ghost_elec_Ha": round(res["E_B_ghost_elec_Ha"], 8),
            "dE_disp_CHG_Ha": round(res["dE_disp_CHG_Ha"], 8),
            "DFT_Elec_Raw_kcal": round(res["DFT_Elec_Raw_kcal"], 3),
            "DFT_Elec_CP_kcal": round(res["DFT_Elec_CP_kcal"], 3),
            "DFT_Disp_CHG_kcal": round(res["DFT_Disp_CHG_kcal"], 3),
            "DFT_Raw_kcal": round(res["DFT_Raw_kcal"], 3),
            "BSSE_kcal": round(res["BSSE_kcal"], 3),
            "DFT_CP_kcal": round(res["DFT_CP_kcal"], 3),
        })

    df_dft = pd.DataFrame(rows)
    dft_csv = OUT_DIR / "DFT_BSSE_Main_Comparison_Table.csv"
    df_dft.to_csv(dft_csv, index=False)

    # Cross-check against Block 2 SAPT0_Main_Comparison_Table.csv
    sapt_main_csv = BLOCK2_DIR / "SAPT0_Main_Comparison_Table.csv"
    stats = {"n_dimers": int(len(df_dft))}
    merged_csv = OUT_DIR / "Merged_SAPT0_vs_DFT_BSSE_42Dimers.csv"

    if sapt_main_csv.exists():
        df_sapt = pd.read_csv(sapt_main_csv)
        sapt_cols = [
            "dimer_id", "regime",
            "SAPT0_Total_kcal", "SAPT0_Elst_kcal", "SAPT0_Exch_kcal",
            "SAPT0_Ind_kcal", "SAPT0_Disp_kcal",
        ]
        df_merged = pd.merge(df_dft, df_sapt[sapt_cols], on=["dimer_id", "regime"], how="left")
        df_merged["Diff_DFT_minus_SAPT0_kcal"] = np.round(
            df_merged["DFT_CP_kcal"] - df_merged["SAPT0_Total_kcal"], 3
        )
        df_merged.to_csv(merged_csv, index=False)

        for label, sub_df in [
            ("ALL_42", df_merged),
            ("NMA_Main_29", df_merged[df_merged["series"] == "NMA_Main"]),
            ("Full_His96_10", df_merged[df_merged["series"] == "Full_His96"]),
        ]:
            valid = sub_df.dropna(subset=["SAPT0_Total_kcal", "DFT_CP_kcal"])
            if len(valid) >= 2:
                diff = valid["DFT_CP_kcal"] - valid["SAPT0_Total_kcal"]
                r_pearson = float(valid["DFT_CP_kcal"].corr(valid["SAPT0_Total_kcal"]))
                r_spearman = float(valid["DFT_CP_kcal"].corr(valid["SAPT0_Total_kcal"], method="spearman"))
                stats[label] = {
                    "n": int(len(valid)),
                    "pearson_r": round(r_pearson, 4),
                    "spearman_rho": round(r_spearman, 4),
                    "MAE_kcal": round(float(np.mean(np.abs(diff))), 3),
                    "RMSE_kcal": round(float(np.sqrt(np.mean(diff ** 2))), 3),
                    "mean_BSSE_kcal": round(float(valid["BSSE_kcal"].mean()), 3),
                    "max_BSSE_kcal": round(float(valid["BSSE_kcal"].max()), 3),
                }
    else:
        df_dft.to_csv(merged_csv, index=False)

    # Dedicated iodine BSSE sanity audit
    df_i = df_dft[df_dft["substituent"].isin(["4-I", "C6F5I_Ref"])]
    stats["iodine_bsse_audit"] = {
        row["dimer_id"]: {
            "DFT_Raw_kcal": float(row["DFT_Raw_kcal"]),
            "BSSE_kcal": float(row["BSSE_kcal"]),
            "DFT_CP_kcal": float(row["DFT_CP_kcal"]),
            "ecp_monB_ghost": int(row["ecp_monB_ghost"]),
        }
        for _, row in df_i.iterrows()
    }

    stats_json = OUT_DIR / "dft_bsse_summary_stats.json"
    atomic_write_json(stats_json, stats)

    zip_path = BASE_DIR / "Block3_DFT_BSSE_Results.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in (dft_csv, merged_csv, stats_json):
            if fn.exists():
                zf.write(fn, arcname=fn.name)

    print(f"\n=== BLOCK 3 COMPLETE IN {(time.time() - t_start) / 60.0:.1f} MIN ===", flush=True)
    if "ALL_42" in stats:
        s_all = stats["ALL_42"]
        print(
            f"DFT-CP vs SAPT0 (ALL 42): Pearson r = {s_all['pearson_r']:.4f}, "
            f"Spearman rho = {s_all['spearman_rho']:.4f}, "
            f"MAE = {s_all['MAE_kcal']:.3f} kcal/mol, "
            f"mean BSSE = {s_all['mean_BSSE_kcal']:.3f} kcal/mol "
            f"(max {s_all['max_BSSE_kcal']:.3f})",
            flush=True,
        )
    print("\n--- Iodine BSSE Sanity Audit (must be small ~0.1-0.6 kcal/mol, ecp_monB_ghost=0) ---")
    for did, v in stats["iodine_bsse_audit"].items():
        print(
            f"  {did:24s} | Raw={v['DFT_Raw_kcal']:+7.3f} | BSSE={v['BSSE_kcal']:+6.3f} | "
            f"CP={v['DFT_CP_kcal']:+7.3f} | ecp_monB_ghost={v['ecp_monB_ghost']}"
        )

    print("\n--- Main Table (42 Dimers) ---")
    show_cols = [
        "substituent", "regime", "d_axis_A", "theta1_deg",
        "DFT_Raw_kcal", "BSSE_kcal", "DFT_Disp_CHG_kcal", "DFT_CP_kcal",
    ]
    if sapt_main_csv.exists():
        print(df_merged[show_cols + ["SAPT0_Total_kcal", "Diff_DFT_minus_SAPT0_kcal"]].to_string(index=False))
    else:
        print(df_dft[show_cols].to_string(index=False))

    print(f"\nArchive ready for upload: {zip_path}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        run_single_worker(sys.argv[2])
    else:
        main()
