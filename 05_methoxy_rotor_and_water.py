#!/usr/bin/env python3
"""
Block 5: Methoxy Torsion Profile (5A) & Full 9-Substituent Hydration Matrix Ar-X...H2O (5B)
Validated Engine Policy (CHECKPOINT.md):
  - Geometry optimizations & relaxed torsion scans: PySCF 2.15.1 wB97X-D/def2-TZVPD
    (HYB_GGA_XC_WB97X_D + exact analytical Chai & Head-Gordon 2008 -D2 energy & gradient,
    DF-JKFIT, grids.level=4, grid_response=True, def2-ECP on real I) + geomeTRIC 1.1.1.
  - Hydration complex cross-validation across all 9 mono-substituted 4-X probes (12 complexes):
      1) Canonical SAPT0 / def2-SVPD (Psi4 1.11, strictly /dev/shm)
      2) Boys-Bernardi Counterpoise DFT-CP BSSE (PySCF wB97X-D/def2-TZVPD + CHG-D2, ecp_monB_ghost=0)
      3) Analytical QTAIM Bader topology (PySCF GTOval_sph_deriv2, |grad|<1e-8, NO Espinosa;
         strictly all-electron sfx2c1e / I:x2c-TZVPPall + I:aug_etb(beta=1.8) on iodine).
"""
import gc
import json
import math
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

# Exact CODATA 2018 constants
KCAL_PER_HA = 627.5094740631
BOHR_TO_ANG = 0.529177210903
ANG_TO_BOHR = 1.0 / BOHR_TO_ANG
JNM6_TO_HA_ANG6 = 1000.0 / 2625.4996394799
R_GAS_KCAL = 1.98720425864083e-3
TEMP_K = 300.0
HBAR_J_S = 1.054571817e-34
KB_J_K = 1.380649e-23
H_PLANCK_J_S = 6.62607015e-34
AMU_KG = 1.66053906660e-27
NA_MOL = 6.02214076e23
J_PER_KCAL = 4184.0

METHOD_VERSION = "Block5_v1_wB97XD_TZVPD_CHGD2_SAPT0_QTAIM"
XC_NAME = "HYB_GGA_XC_WB97X_D"
BASIS_NAME = "def2-tzvpd"
AUXBASIS_NAME = "def2-universal-jkfit"
IODINE_X2C_BASIS = "x2c-TZVPPall"
IODINE_ETB_BETA = 1.8
ECP_ELEMENTS = {"I"}
GRIDS_LEVEL = 4
SCF_CONV_OPT = 1e-8
SCF_CONV_QTAIM = 1e-9

BASE_DIR = Path(__file__).resolve().parent
MONO_DIR = BASE_DIR / "structures" / "monomers"
OUT_DIR = BASE_DIR / "results_block5_methoxy_water"
CACHE_MONO_DIR = OUT_DIR / "cache_monomers"
CACHE_5A_DIR = OUT_DIR / "cache_5a_torsions"
CACHE_5B_OPT_DIR = OUT_DIR / "cache_5b_opt"
CACHE_5B_ANA_DIR = OUT_DIR / "cache_5b_analysis"
STRUCT_5A_DIR = OUT_DIR / "structures_5a_scans"
STRUCT_5B_DIR = OUT_DIR / "structures_5b_water"
LOG_DIR = OUT_DIR / "logs"
RAM_SCRATCH_ROOT = Path("/dev/shm/pyscf_nutlin_block5")

CHG_D2_PARAMS = {
    "H": (0.14, 1.001), "C": (1.75, 1.452), "N": (1.23, 1.397), "O": (0.70, 1.342),
    "F": (0.75, 1.287), "Cl": (5.07, 1.639), "Br": (12.47, 1.749), "I": (31.50, 1.892),
}
ATOMIC_MASS = {
    "H": 1.00784, "C": 12.011, "N": 14.007, "O": 15.999,
    "F": 18.998, "Cl": 35.45, "Br": 79.904, "I": 126.904,
}
ATOMIC_NUM = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "Cl": 17, "Br": 35, "I": 53}

# Full 9-ligand mono-substituted 4-X series (Paper #1 clean scope)
MONOMER_FILES = {
    "4-H": MONO_DIR / "4H_Jaguar_opt.xyz",
    "4-F": MONO_DIR / "4F_Jaguar_opt.xyz",
    "4-Cl": MONO_DIR / "4Cl_Jaguar_opt.xyz",
    "4-Br": MONO_DIR / "4Br_Jaguar_opt.xyz",
    "4-I": MONO_DIR / "4I_Jaguar_opt.xyz",
    "4-CH3": MONO_DIR / "4CH3_Jaguar_opt.xyz",
    "4-CF3": MONO_DIR / "4CF3_Jaguar_opt.xyz",
    "4-CN": MONO_DIR / "4CN_Jaguar_opt.xyz",
    "4-OCH3": MONO_DIR / "4OCH3_Jaguar_opt.xyz",
}

TORSION_SPECS = [
    {
        "scan_id": "4OCH3_para",
        "substituent": "4-OCH3",
        "rotor_name": "para-OCH3 (C5-C4-O1-C0)",
        "monomer_key": "4-OCH3",
        "dih_idx": [8, 2, 1, 0],
        "rot_group": [0, 9, 10, 11],
        "angles": [0, 15, 30, 45, 60, 75, 90, 180],
        "sym_180": True,
    },
]

# Full 9-substituent micro-hydration matrix (12 complexes)
WATER_COMPLEX_SPECS = [
    {"complex_id": "4H_H2O_pi", "substituent": "4-H", "monomer_key": "4-H",
     "motif": "Ar-H...H2O (ring O-H...pi baseline)", "mode": "pi_ring",
     "ring_idx": [1, 2, 3, 4, 5, 6], "idx_para": 4},
    {"complex_id": "4F_H2O_HB", "substituent": "4-F", "monomer_key": "4-F",
     "motif": "C-F...H-OH + ortho-CH...Ow", "mode": "f_hb",
     "idx_X": 5, "idx_Car": 4, "idx_Haux": 12},
    {"complex_id": "4Cl_H2O_XB", "substituent": "4-Cl", "monomer_key": "4-Cl",
     "motif": "C-Cl...Ow (axial sigma-hole start)", "mode": "hal_xb",
     "idx_X": 5, "idx_Car": 4, "d_start": 3.18},
    {"complex_id": "4Cl_H2O_HB", "substituent": "4-Cl", "monomer_key": "4-Cl",
     "motif": "Cl_belt...H-OH (equatorial H-bond)", "mode": "hal_hb",
     "idx_X": 5, "idx_Car": 4, "idx_Haux": 12, "d_xh": 2.55},
    {"complex_id": "4Br_H2O_XB", "substituent": "4-Br", "monomer_key": "4-Br",
     "motif": "C-Br...Ow (axial sigma-hole)", "mode": "hal_xb",
     "idx_X": 5, "idx_Car": 4, "d_start": 3.15},
    {"complex_id": "4Br_H2O_HB", "substituent": "4-Br", "monomer_key": "4-Br",
     "motif": "Br_belt...H-OH (equatorial H-bond)", "mode": "hal_hb",
     "idx_X": 5, "idx_Car": 4, "idx_Haux": 12, "d_xh": 2.68},
    {"complex_id": "4I_H2O_XB", "substituent": "4-I", "monomer_key": "4-I",
     "motif": "C-I...Ow (axial sigma-hole)", "mode": "hal_xb",
     "idx_X": 5, "idx_Car": 4, "d_start": 3.12},
    {"complex_id": "4I_H2O_HB", "substituent": "4-I", "monomer_key": "4-I",
     "motif": "I_belt...H-OH (equatorial H-bond)", "mode": "hal_hb",
     "idx_X": 5, "idx_Car": 4, "idx_Haux": 12, "d_xh": 2.82},
    {"complex_id": "4CH3_H2O", "substituent": "4-CH3", "monomer_key": "4-CH3",
     "motif": "Ar-CH3...H2O (ring O-H...pi control)", "mode": "ch3_ctrl",
     "idx_Cme": 5, "idx_Car": 4, "idx_Hme": 13, "ring_idx": [1, 2, 3, 4, 6, 7]},
    {"complex_id": "4CF3_H2O", "substituent": "4-CF3", "monomer_key": "4-CF3",
     "motif": "CF3...H-OH (local fluorocarbon contact)", "mode": "cf3_hb",
     "idx_Ccf3": 5, "idx_Car": 4, "idx_F": 8, "idx_Haux": 15, "f_idxs": [6, 7, 8]},
    {"complex_id": "4CN_H2O_HB", "substituent": "4-CN", "monomer_key": "4-CN",
     "motif": "C#N...H-OH (linear H-bond acceptor)", "mode": "cn_hb",
     "idx_N": 6, "idx_Cnit": 5},
    {"complex_id": "4OCH3_H2O", "substituent": "4-OCH3", "monomer_key": "4-OCH3",
     "motif": "para-O...H2O (H-bond acceptor)", "mode": "ether_O",
     "idx_O": 1, "idx_Car": 2, "idx_Cme": 0, "idx_Haux": 12},
]


def atomic_write_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def read_xyz(path: Path):
    lines = [l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    n = int(lines[0])
    return [[sp[0], float(sp[1]), float(sp[2]), float(sp[3])] for sp in (l.split() for l in lines[2 : 2 + n])]


def write_xyz(path: Path, atoms, comment=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [str(len(atoms)), comment] + [f"{el:2s} {x:16.10f} {y:16.10f} {z:16.10f}" for el, x, y, z in atoms]
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def chg_d2_energy_and_grad(atoms):
    """Exact Chai & Head-Gordon (2008) pairwise -D2 energy [Ha] and gradient [Ha/Bohr]."""
    n = len(atoms)
    coords = np.array([[a[1], a[2], a[3]] for a in atoms], dtype=np.float64)
    c6 = np.array([CHG_D2_PARAMS[a[0]][0] * JNM6_TO_HA_ANG6 for a in atoms], dtype=np.float64)
    r0 = np.array([CHG_D2_PARAMS[a[0]][1] for a in atoms], dtype=np.float64)
    e_tot = 0.0
    grad = np.zeros((n, 3), dtype=np.float64)
    for i in range(n - 1):
        for j in range(i + 1, n):
            rij = coords[i] - coords[j]
            r = float(np.linalg.norm(rij))
            if r < 1e-8:
                continue
            r_sum = r0[i] + r0[j]
            c6_ij = math.sqrt(c6[i] * c6[j])
            u = 6.0 * ((r / r_sum) ** -12)
            f = 1.0 / (1.0 + u)
            e_ij = -f * c6_ij / (r ** 6)
            e_tot += e_ij
            de_dr = (e_ij / r) * (6.0 - 12.0 * f)
            g_vec = (de_dr / r) * rij * BOHR_TO_ANG
            grad[i] += g_vec
            grad[j] -= g_vec
    return float(e_tot), grad


def verify_chg_d2_grad():
    test_atoms = [["C", 0.0, 0.0, 0.0], ["O", 1.36, 0.25, -0.15], ["I", -2.09, 1.45, 0.80], ["H", 2.15, -0.45, 0.65]]
    _, g_ana = chg_d2_energy_and_grad(test_atoms)
    eps = 1e-5
    g_num = np.zeros_like(g_ana)
    for i in range(len(test_atoms)):
        for k in range(3):
            ap, am = [list(a) for a in test_atoms], [list(a) for a in test_atoms]
            ap[i][1 + k] += eps
            am[i][1 + k] -= eps
            ep, _ = chg_d2_energy_and_grad(ap)
            em, _ = chg_d2_energy_and_grad(am)
            g_num[i, k] = ((ep - em) / (2.0 * eps)) * BOHR_TO_ANG
    max_err = float(np.max(np.abs(g_ana - g_num)))
    if max_err > 1e-9:
        raise RuntimeError(f"CHG-D2 analytical gradient check FAILED: max_err={max_err:.3e}")
    return max_err


def wrap_deg(deg: float) -> float:
    return float((deg + 180.0) % 360.0 - 180.0)


def calc_dihedral_deg(atoms, idx4) -> float:
    i, j, k, l = idx4
    pts = np.array([[a[1], a[2], a[3]] for a in atoms], dtype=np.float64)
    b0, b1, b2 = pts[i] - pts[j], pts[k] - pts[j], pts[l] - pts[k]
    b1 = b1 / np.linalg.norm(b1)
    v, w = b0 - np.dot(b0, b1) * b1, b2 - np.dot(b2, b1) * b1
    return float(np.degrees(np.arctan2(float(np.dot(np.cross(b1, v), w)), float(np.dot(v, w)))))


def rotate_group_to_dihedral(atoms, idx4, rot_group, target_deg: float):
    delta = math.radians(wrap_deg(target_deg - calc_dihedral_deg(atoms, idx4)))
    pts = np.array([[a[1], a[2], a[3]] for a in atoms], dtype=np.float64)
    origin, axis = pts[idx4[2]].copy(), unit_vec(pts[idx4[2]] - pts[idx4[1]])
    c, s = math.cos(delta), math.sin(delta)
    out = [list(a) for a in atoms]
    for idx in rot_group:
        v = pts[idx] - origin
        np_xyz = origin + v * c + np.cross(axis, v) * s + axis * np.dot(axis, v) * (1.0 - c)
        out[idx][1], out[idx][2], out[idx][3] = float(np_xyz[0]), float(np_xyz[1]), float(np_xyz[2])
    if abs(wrap_deg(calc_dihedral_deg(out, idx4) - target_deg)) > 1e-3:
        raise RuntimeError("Dihedral rotation mismatch")
    return out


def unit_vec(v):
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ValueError("Zero-length vector")
    return v / n


def initial_h2o_atoms():
    r_oh, half = 0.958, math.radians(104.5 / 2.0)
    return [["O", 0.0, 0.0, 0.0], ["H", r_oh * math.sin(half), r_oh * math.cos(half), 0.0],
            ["H", -r_oh * math.sin(half), r_oh * math.cos(half), 0.0]]


def build_water_complex_initial(ar_atoms, h2o_opt_atoms, spec):
    """Build chemically accurate, clash-free starting geometry for Ar-X...H2O."""
    pts = np.array([[a[1], a[2], a[3]] for a in ar_atoms], dtype=np.float64)
    p_o = np.array(h2o_opt_atoms[0][1:], dtype=np.float64)
    p_h1 = np.array(h2o_opt_atoms[1][1:], dtype=np.float64)
    p_h2 = np.array(h2o_opt_atoms[2][1:], dtype=np.float64)
    r_oh = float(np.linalg.norm(p_h1 - p_o))
    ang_hoh = math.acos(np.clip(np.dot(unit_vec(p_h1 - p_o), unit_vec(p_h2 - p_o)), -1.0, 1.0))

    mode = spec["mode"]
    if mode == "ether_O":
        pO = pts[spec["idx_O"]]
        u1, u2 = unit_vec(pts[spec["idx_Car"]] - pO), unit_vec(pts[spec["idx_Cme"]] - pO)
        bis, normal = unit_vec(-(u1 + u2)), unit_vec(np.cross(u1, u2))
        dir_lp = unit_vec(math.cos(math.radians(22.0)) * bis + math.sin(math.radians(22.0)) * normal)
        h1_pos = pO + 1.92 * dir_lp
        ow_pos = h1_pos + r_oh * unit_vec(0.92 * dir_lp + 0.39 * unit_vec(pts[spec["idx_Haux"]] - h1_pos))
        v1 = unit_vec(h1_pos - ow_pos)
        away = unit_vec(ow_pos - pts.mean(axis=0))
        perp = unit_vec(away - np.dot(away, v1) * v1)
        h2_pos = ow_pos + r_oh * (math.cos(ang_hoh) * v1 + math.sin(ang_hoh) * perp)
    elif mode == "hal_xb":
        pX = pts[spec["idx_X"]]
        axis = unit_vec(pX - pts[spec["idx_Car"]])
        ow_pos = pX + float(spec["d_start"]) * axis
        perp = unit_vec(np.cross(axis, np.array([1.0, 0.2, 0.0])))
        half = ang_hoh / 2.0
        h1_pos = ow_pos + r_oh * (math.cos(half) * axis + math.sin(half) * perp)
        h2_pos = ow_pos + r_oh * (math.cos(half) * axis - math.sin(half) * perp)
    elif mode == "hal_hb":
        pX, pC, pH = pts[spec["idx_X"]], pts[spec["idx_Car"]], pts[spec["idx_Haux"]]
        axis = unit_vec(pX - pC)
        side = unit_vec((pH - pX) - np.dot(pH - pX, axis) * axis)
        out = unit_vec(np.cross(axis, side))
        dir_belt = unit_vec(side + 0.10 * axis + 0.15 * out)
        h1_pos = pX + float(spec["d_xh"]) * dir_belt
        ow_pos = h1_pos + r_oh * unit_vec(dir_belt - 0.30 * axis)
        v1 = unit_vec(h1_pos - ow_pos)
        away = unit_vec(ow_pos - pts.mean(axis=0))
        perp = unit_vec(away - np.dot(away, v1) * v1)
        h2_pos = ow_pos + r_oh * (math.cos(ang_hoh) * v1 + math.sin(ang_hoh) * perp)
    elif mode == "f_hb":
        pF, pC, pH = pts[spec["idx_X"]], pts[spec["idx_Car"]], pts[spec["idx_Haux"]]
        axis = unit_vec(pF - pC)
        side = unit_vec((pH - pF) - np.dot(pH - pF, axis) * axis)
        out = unit_vec(np.cross(axis, side))
        dir_f = unit_vec(0.86 * side + 0.48 * axis + 0.17 * out)
        h1_pos = pF + 2.10 * dir_f
        ow_pos = h1_pos + r_oh * unit_vec(0.85 * dir_f - 0.50 * axis + 0.15 * side)
        v1 = unit_vec(h1_pos - ow_pos)
        away = unit_vec(ow_pos - pts.mean(axis=0))
        perp = unit_vec(away - np.dot(away, v1) * v1)
        h2_pos = ow_pos + r_oh * (math.cos(ang_hoh) * v1 + math.sin(ang_hoh) * perp)
    elif mode == "cn_hb":
        pN, pC = pts[spec["idx_N"]], pts[spec["idx_Cnit"]]
        axis = unit_vec(pN - pC)
        tilt = unit_vec(axis + 0.10 * np.array([1.0, 0.2, 0.0]))
        h1_pos = pN + 2.05 * tilt
        ow_pos = h1_pos + r_oh * tilt
        v1 = unit_vec(h1_pos - ow_pos)
        perp = unit_vec(np.cross(v1, np.array([0.0, 1.0, 0.0])))
        h2_pos = ow_pos + r_oh * (math.cos(ang_hoh) * v1 + math.sin(ang_hoh) * perp)
    elif mode == "cf3_hb":
        pF, pC, pCar, pH = pts[spec["idx_F"]], pts[spec["idx_Ccf3"]], pts[spec["idx_Car"]], pts[spec["idx_Haux"]]
        axis = unit_vec(pC - pCar)
        u_cf = unit_vec(pF - pC)
        dir_h1 = unit_vec(0.88 * u_cf + 0.45 * unit_vec(pH - pC))
        h1_pos = pF + 2.25 * dir_h1
        ow_pos = h1_pos + r_oh * unit_vec(0.85 * dir_h1 - 0.52 * axis)
        v1 = unit_vec(h1_pos - ow_pos)
        away = unit_vec(ow_pos - pCar)
        perp = unit_vec(away - np.dot(away, v1) * v1)
        h2_pos = ow_pos + r_oh * (math.cos(ang_hoh) * v1 + math.sin(ang_hoh) * perp)
    elif mode == "pi_ring":
        rpts = pts[spec["ring_idx"]]
        rc = rpts.mean(axis=0)
        normal = unit_vec(np.cross(rpts[1] - rpts[0], rpts[2] - rpts[0]))
        in_plane = unit_vec(rpts[3] - rpts[0])
        ow_pos = rc + 3.25 * normal + 0.15 * in_plane
        half = ang_hoh / 2.0
        h1_pos = ow_pos + r_oh * (math.cos(half) * (-normal) + math.sin(half) * in_plane)
        h2_pos = ow_pos + r_oh * (math.cos(half) * (-normal) - math.sin(half) * in_plane)
    elif mode == "ch3_ctrl":
        pC, pH = pts[spec["idx_Cme"]], pts[spec["idx_Hme"]]
        dir_ch = unit_vec(pH - pC)
        ow_pos = pH + 2.55 * dir_ch
        perp = unit_vec(np.cross(dir_ch, np.array([0.0, 1.0, 0.1])))
        half = ang_hoh / 2.0
        h1_pos = ow_pos + r_oh * (math.cos(half) * dir_ch + math.sin(half) * perp)
        h2_pos = ow_pos + r_oh * (math.cos(half) * dir_ch - math.sin(half) * perp)
    else:
        raise ValueError(f"Unknown hydration mode: {mode}")

    water_atoms = [
        ["O", float(ow_pos[0]), float(ow_pos[1]), float(ow_pos[2])],
        ["H", float(h1_pos[0]), float(h1_pos[1]), float(h1_pos[2])],
        ["H", float(h2_pos[0]), float(h2_pos[1]), float(h2_pos[2])],
    ]
    return [list(a) for a in ar_atoms] + water_atoms


def _cleanup_df(mf):
    if mf is None or not hasattr(mf, "with_df") or mf.with_df is None:
        return
    rsh = getattr(mf.with_df, "_rsh_df", None)
    if isinstance(rsh, dict):
        for sub_df in rsh.values():
            try:
                sub_df.reset()
            except Exception:
                pass
    try:
        mf.with_df.reset()
    except Exception:
        pass


def load_iodine_x2c_basis():
    from pyscf import gto
    try:
        return gto.basis.load(IODINE_X2C_BASIS.lower(), "I")
    except Exception:
        import basis_set_exchange as bse
        return gto.basis.parse(bse.get_basis(IODINE_X2C_BASIS, elements=["I"], fmt="nwchem"))


def run_pyscf_opt_worker(cfg_json: str):
    """Isolated worker: PySCF wB97X-D/def2-TZVPD (+ def2-ECP on real I) + analytical CHG-D2 + geomeTRIC."""
    cfg = json.loads(cfg_json)
    t0 = time.time()
    from pyscf import gto, dft, lib
    import geometric.engine
    import geometric.molecule
    import geometric.optimize
    import geometric.params

    lib.num_threads(int(cfg["threads"]))
    scratch_dir = Path(cfg["scratch_dir"])
    scratch_dir.mkdir(parents=True, exist_ok=True)
    atoms_init = cfg["atoms"]
    elems = [a[0] for a in atoms_init]
    uniq_els = sorted(set(elems))
    ecp_dict = {el: BASIS_NAME for el in uniq_els if el in ECP_ELEMENTS}
    max_mem = int(cfg["max_memory_mb"])
    cderi_file = scratch_dir / "step_cderi.h5"

    mol_geo = geometric.molecule.Molecule()
    mol_geo.elem = list(elems)
    mol_geo.xyzs = [np.array([[a[1], a[2], a[3]] for a in atoms_init], dtype=np.float64)]
    state = {"dm0": None, "step": 0, "last_e_elec": 0.0, "last_e_d2": 0.0}

    class PySCFCHGD2Engine(geometric.engine.Engine):
        def calc_new(self, coords, dirname):
            state["step"] += 1
            xyz_ang = np.asarray(coords, dtype=np.float64).reshape(-1, 3) * BOHR_TO_ANG
            cur_atoms = [[elems[i], float(xyz_ang[i, 0]), float(xyz_ang[i, 1]), float(xyz_ang[i, 2])] for i in range(len(elems))]
            mol = gto.Mole()
            mol.atom = [(elems[i], tuple(xyz_ang[i])) for i in range(len(elems))]
            mol.unit = "Angstrom"
            mol.basis = BASIS_NAME
            if ecp_dict:
                mol.ecp = ecp_dict
            mol.charge = 0
            mol.spin = 0
            mol.verbose = 0
            mol.max_memory = max_mem
            mol.build()

            mf = dft.RKS(mol).density_fit(auxbasis=AUXBASIS_NAME)
            mf.xc = XC_NAME
            mf.grids.level = GRIDS_LEVEL
            mf.conv_tol = SCF_CONV_OPT
            mf.max_cycle = 120
            mf.max_memory = max_mem
            mf.with_df.max_memory = max_mem
            mf.with_df._cderi_to_save = str(cderi_file)
            try:
                e_elec = float(mf.kernel(dm0=state["dm0"]))
                if not mf.converged:
                    e_elec = float(mf.kernel())
                if not mf.converged:
                    mf = mf.newton()
                    e_elec = float(mf.kernel())
                if not mf.converged:
                    raise RuntimeError(f"SCF failed to converge at opt step {state['step']} for {cfg['task_id']}")
                state["dm0"] = mf.make_rdm1()
                g_obj = mf.nuc_grad_method()
                g_obj.grid_response = True
                g_elec = np.asarray(g_obj.kernel(), dtype=np.float64)
                e_d2, g_d2 = chg_d2_energy_and_grad(cur_atoms)
                state["last_e_elec"], state["last_e_d2"] = e_elec, e_d2
                return {"energy": float(e_elec + e_d2), "gradient": (g_elec + g_d2).ravel()}
            finally:
                _cleanup_df(mf)
                try:
                    cderi_file.unlink(missing_ok=True)
                except Exception:
                    pass
                del mf, mol
                gc.collect()

    constraints_path = None
    if cfg.get("constrain_dihedral") is not None:
        idx4, phi_deg = cfg["constrain_dihedral"]["idx4"], float(cfg["constrain_dihedral"]["phi_deg"])
        constraints_path = str(scratch_dir / "constraints.txt")
        i1, j1, k1, l1 = [int(x) + 1 for x in idx4]
        Path(constraints_path).write_text(f"$set\ndihedral {i1} {j1} {k1} {l1} {phi_deg:.6f}\n", encoding="utf-8")

    in_xyz = scratch_dir / "opt_in.xyz"
    write_xyz(in_xyz, atoms_init, comment=cfg["task_id"])
    opt_kwargs = dict(
        customengine=PySCFCHGD2Engine(mol_geo), check=0, constraints=constraints_path,
        maxiter=int(cfg.get("maxiter", 90)), input=str(in_xyz), prefix=str(scratch_dir / "geom"), verbose=0,
    )
    if cfg.get("flat_pes"):
        conv_list = ["energy", "1e-6", "grms", "3e-4", "gmax", "4.5e-4", "drms", "5e-3", "dmax", "1.5e-2"]
        try:
            geometric.params.OptParams(converge=conv_list)
            opt_kwargs["converge"] = conv_list
        except Exception:
            pass

    res_mol = geometric.optimize.run_optimizer(**opt_kwargs)
    final_xyz = np.asarray(res_mol.xyzs[-1], dtype=np.float64)
    final_atoms = [[elems[i], float(final_xyz[i, 0]), float(final_xyz[i, 1]), float(final_xyz[i, 2])] for i in range(len(elems))]

    dih_actual = None
    if cfg.get("constrain_dihedral") is not None:
        idx4, phi_tgt = cfg["constrain_dihedral"]["idx4"], float(cfg["constrain_dihedral"]["phi_deg"])
        dih_actual = calc_dihedral_deg(final_atoms, idx4)
        if abs(wrap_deg(dih_actual - phi_tgt)) > 0.5:
            raise RuntimeError(f"Dihedral constraint drift on {cfg['task_id']}: target={phi_tgt}, actual={dih_actual:.3f}")

    e_elec_fin = state["last_e_elec"]
    e_d2_fin, _ = chg_d2_energy_and_grad(final_atoms)
    result = {
        "method_version": METHOD_VERSION, "task_id": cfg["task_id"], "n_steps": int(state["step"]),
        "E_elec_Ha": float(e_elec_fin), "E_d2_Ha": float(e_d2_fin), "E_total_Ha": float(e_elec_fin + e_d2_fin),
        "dihedral_actual_deg": dih_actual, "atoms": final_atoms, "elapsed_sec": round(time.time() - t0, 2),
    }
    if cfg.get("xyz_out"):
        write_xyz(Path(cfg["xyz_out"]), final_atoms, comment=f"{cfg['task_id']} E={result['E_total_Ha']:.8f} Ha")
    atomic_write_json(Path(cfg["json_out"]), result)


def _eval_rho_grad_hess(mol, dm, pt_bohr):
    ao = mol.eval_gto("GTOval_sph_deriv2", np.asarray(pt_bohr, dtype=np.float64).reshape(1, 3))
    v = ao[0, 0]
    gx, gy, gz = ao[1, 0], ao[2, 0], ao[3, 0]
    xx, xy, xz = ao[4, 0], ao[5, 0], ao[6, 0]
    yy, yz, zz = ao[7, 0], ao[8, 0], ao[9, 0]
    dv = dm @ v
    rho = float(np.dot(v, dv))
    grad = 2.0 * np.array([np.dot(gx, dv), np.dot(gy, dv), np.dot(gz, dv)], dtype=np.float64)
    dgx, dgy, dgz = dm @ gx, dm @ gy, dm @ gz
    hxx, hyy, hzz = 2.0 * (np.dot(xx, dv) + np.dot(gx, dgx)), 2.0 * (np.dot(yy, dv) + np.dot(gy, dgy)), 2.0 * (np.dot(zz, dv) + np.dot(gz, dgz))
    hxy, hxz, hyz = 2.0 * (np.dot(xy, dv) + np.dot(gx, dgy)), 2.0 * (np.dot(xz, dv) + np.dot(gx, dgz)), 2.0 * (np.dot(yz, dv) + np.dot(gy, dgz))
    hess = np.array([[hxx, hxy, hxz], [hxy, hyy, hyz], [hxz, hyz, hzz]], dtype=np.float64)
    g_kin = 0.5 * float(np.dot(gx, dgx) + np.dot(gy, dgy) + np.dot(gz, dgz))
    return rho, grad, hess, float(hxx + hyy + hzz), g_kin


def _trace_bond_path(mol, dm, r_bcp, v3, coords_bohr, step=0.05, max_steps=450):
    def ascend(r0, direction):
        r, path_len = r0 + 0.02 * direction, 0.02
        for _ in range(max_steps):
            dists = np.linalg.norm(coords_bohr - r, axis=1)
            hit = int(np.argmin(dists))
            if dists[hit] < 0.30:
                return hit, path_len + float(dists[hit])
            _, g1, _, _, _ = _eval_rho_grad_hess(mol, dm, r)
            n1 = float(np.linalg.norm(g1))
            if n1 < 1e-12:
                return None, path_len
            k1 = g1 / n1
            _, g2, _, _, _ = _eval_rho_grad_hess(mol, dm, r + 0.5 * step * k1)
            n2 = float(np.linalg.norm(g2)); k2 = g2 / n2 if n2 > 1e-12 else k1
            _, g3, _, _, _ = _eval_rho_grad_hess(mol, dm, r + 0.5 * step * k2)
            n3 = float(np.linalg.norm(g3)); k3 = g3 / n3 if n3 > 1e-12 else k2
            _, g4, _, _, _ = _eval_rho_grad_hess(mol, dm, r + step * k3)
            n4 = float(np.linalg.norm(g4)); k4 = g4 / n4 if n4 > 1e-12 else k3
            dr = (step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            r = r + dr
            path_len += float(np.linalg.norm(dr))
        return None, path_len

    a1, l1 = ascend(r_bcp, v3)
    a2, l2 = ascend(r_bcp, -v3)
    return a1, a2, (l1 + l2) * BOHR_TO_ANG


def _find_intermolecular_bcps(mol, dm, atoms, n_monA):
    coords_bohr = np.array([[a[1], a[2], a[3]] for a in atoms], dtype=np.float64) * ANG_TO_BOHR
    seeds = []
    for i in range(n_monA):
        for j in range(n_monA, len(atoms)):
            if float(np.linalg.norm(coords_bohr[i] - coords_bohr[j])) * BOHR_TO_ANG <= 4.5:
                for frac in (0.38, 0.50, 0.62):
                    seeds.append((1.0 - frac) * coords_bohr[i] + frac * coords_bohr[j])

    found = []
    for r0 in seeds:
        r, converged = r0.copy(), False
        for _ in range(70):
            rho, g, h, lap, g_kin = _eval_rho_grad_hess(mol, dm, r)
            if float(np.linalg.norm(g)) < 1e-10:
                converged = True
                break
            evals, evecs = np.linalg.eigh(h)
            if np.any(np.abs(evals) < 1e-12):
                break
            step_vec = -evecs @ ((evecs.T @ g) / evals)
            sn = float(np.linalg.norm(step_vec))
            if sn > 0.25:
                step_vec *= 0.25 / sn
            r = r + step_vec
            if float(np.min(np.linalg.norm(coords_bohr - r, axis=1))) < 0.20:
                break
        if not converged:
            continue
        rho, g, h, lap, g_kin = _eval_rho_grad_hess(mol, dm, r)
        gn = float(np.linalg.norm(g))
        if gn >= 1e-8 or rho < 1e-4:
            continue
        evals, evecs = np.linalg.eigh(h)
        if not (evals[0] < 0.0 and evals[1] < 0.0 and evals[2] > 0.0):
            continue
        if any(np.linalg.norm(r - prev["r_bohr"]) < 0.08 for prev in found):
            continue
        a1, a2, bp_len = _trace_bond_path(mol, dm, r, evecs[:, 2], coords_bohr)
        if a1 is None or a2 is None:
            continue
        if (a1 < n_monA and a2 >= n_monA) or (a2 < n_monA and a1 >= n_monA):
            ia, ib = (a1, a2) if a1 < n_monA else (a2, a1)
            d_ab = float(np.linalg.norm(coords_bohr[ia] - coords_bohr[ib])) * BOHR_TO_ANG
            v_pot = 0.25 * lap - 2.0 * g_kin
            h_tot = g_kin + v_pot
            found.append({
                "r_bohr": r, "atom_A_idx": int(ia), "atom_A_label": f"{atoms[ia][0]}{ia+1}",
                "atom_B_idx": int(ib - n_monA), "atom_B_label": f"{atoms[ib][0]}w{ib - n_monA + 1}",
                "pair_label": f"{atoms[ia][0]}{ia+1}--{atoms[ib][0]}w",
                "dist_AB_A": round(d_ab, 4), "bond_path_A": round(bp_len, 4),
                "bp_curvature_ratio": round(bp_len / d_ab, 4) if d_ab > 1e-6 else 1.0,
                "rho_au": float(rho), "lap_rho_au": float(lap),
                "lambda1_au": float(evals[0]), "lambda2_au": float(evals[1]), "lambda3_au": float(evals[2]),
                "ellipticity": float((evals[0] / evals[1] - 1.0) if abs(evals[1]) > 1e-15 else 0.0),
                "G_au": float(g_kin), "V_au": float(v_pot), "H_au": float(h_tot),
                "absV_over_G": float(abs(v_pot) / g_kin if g_kin > 1e-15 else 0.0),
                "grad_norm_au": float(gn),
                "bcp_x_A": round(float(r[0] * BOHR_TO_ANG), 4),
                "bcp_y_A": round(float(r[1] * BOHR_TO_ANG), 4),
                "bcp_z_A": round(float(r[2] * BOHR_TO_ANG), 4),
            })

    found.sort(key=lambda b: b["rho_au"], reverse=True)
    for b in found:
        b.pop("r_bohr", None)
    return found


def run_water_analysis_worker(cfg_json: str):
    """Isolated worker: SAPT0/def2-SVPD (Psi4) + DFT-CP BSSE (PySCF, ECP-safe) + AE QTAIM (sfx2c1e on I)."""
    cfg = json.loads(cfg_json)
    t0 = time.time()
    scratch_dir = Path(cfg["scratch_dir"])
    scratch_dir.mkdir(parents=True, exist_ok=True)
    threads, max_mem = int(cfg["threads"]), int(cfg["max_memory_mb"])
    atoms, n_monA = cfg["atoms"], int(cfg["n_monA"])
    atoms_A, atoms_B = atoms[:n_monA], atoms[n_monA:]
    has_i = any(a[0] == "I" for a in atoms)

    # ---- 1. Canonical SAPT0 / def2-SVPD in Psi4 1.11 (strictly /dev/shm) ----
    import psi4
    psi4.core.clean()
    psi4.set_num_threads(threads)
    psi4.set_memory(f"{max_mem} MB")
    psi4.core.IOManager.shared_object().set_default_path(str(scratch_dir))
    psi4.core.set_output_file(str(LOG_DIR / f"{cfg['complex_id']}_sapt0.log"), False)
    lines_A = [f"{el} {x:.10f} {y:.10f} {z:.10f}" for el, x, y, z in atoms_A]
    lines_B = [f"{el} {x:.10f} {y:.10f} {z:.10f}" for el, x, y, z in atoms_B]
    psi4.geometry("0 1\n" + "\n".join(lines_A) + "\n--\n0 1\n" + "\n".join(lines_B) + "\nunits angstrom\nsymmetry c1\nno_reorient\nno_com\n")
    psi4.set_options({
        "basis": "def2-svpd", "df_basis_scf": "def2-universal-jkfit", "df_basis_sapt": "def2-tzvpp-ri",
        "scf_type": "df", "freeze_core": "true", "e_convergence": 1e-8, "d_convergence": 1e-8,
    })
    psi4.energy("sapt0")
    sapt_elst = float(psi4.variable("SAPT ELST ENERGY")) * KCAL_PER_HA
    sapt_exch = float(psi4.variable("SAPT EXCH ENERGY")) * KCAL_PER_HA
    sapt_ind = float(psi4.variable("SAPT IND ENERGY")) * KCAL_PER_HA
    sapt_disp = float(psi4.variable("SAPT DISP ENERGY")) * KCAL_PER_HA
    sapt_tot = float(psi4.variable("SAPT TOTAL ENERGY")) * KCAL_PER_HA
    psi4.core.clean()

    # ---- 2. Boys-Bernardi Counterpoise DFT-CP BSSE in PySCF 2.15.1 ----
    from pyscf import gto, dft, df, lib
    lib.num_threads(threads)

    def build_mol(atom_list, basis_dict, ecp_dict=None):
        m = gto.Mole()
        m.atom = [(a[0], (a[1], a[2], a[3])) for a in atom_list]
        m.unit = "Angstrom"
        m.basis = basis_dict
        if ecp_dict:
            m.ecp = ecp_dict
        m.charge = 0
        m.spin = 0
        m.verbose = 0
        m.max_memory = max_mem
        m.build()
        return m

    def make_rks(mol, aux_dict, shared_df=None, tol=SCF_CONV_OPT):
        mf = dft.RKS(mol).density_fit(auxbasis=aux_dict)
        mf.xc = XC_NAME
        mf.grids.level = GRIDS_LEVEL
        mf.conv_tol = tol
        mf.max_cycle = 120
        mf.max_memory = max_mem
        if shared_df is not None:
            mf.with_df = shared_df
        else:
            mf.with_df.max_memory = max_mem
        return mf

    uniq_els = sorted({a[0] for a in atoms})
    bas_full = {el: BASIS_NAME for el in uniq_els}
    aux_full = {el: AUXBASIS_NAME for el in uniq_els}
    for el in uniq_els:
        bas_full[f"X-{el}"] = gto.basis.load(BASIS_NAME, el)
        aux_full[f"X-{el}"] = gto.basis.load(AUXBASIS_NAME, el)
    ecp_a = {el: BASIS_NAME for el in sorted({a[0] for a in atoms_A}) if el in ECP_ELEMENTS}

    mol_ab = build_mol(atoms, bas_full, ecp_a)
    mol_a = build_mol(atoms_A, bas_full, ecp_a)
    mol_b = build_mol(atoms_B, bas_full, None)
    mol_a_gh = build_mol(atoms_A + [[f"X-{a[0]}", a[1], a[2], a[3]] for a in atoms_B], bas_full, ecp_a)
    mol_b_gh = build_mol([[f"X-{a[0]}", a[1], a[2], a[3]] for a in atoms_A] + atoms_B, bas_full, None)

    assert len(mol_a_gh._ecpbas) == len(mol_a._ecpbas), "ECP mismatch on A+ghB"
    assert len(mol_b_gh._ecpbas) == 0, "ECP leaked onto ghost monomer A (X-I)!"
    assert mol_a_gh.nelectron == mol_a.nelectron and mol_b_gh.nelectron == mol_b.nelectron
    assert abs(mol_a_gh.energy_nuc() - mol_a.energy_nuc()) < 1e-10
    assert abs(mol_b_gh.energy_nuc() - mol_b.energy_nuc()) < 1e-10
    assert float(np.max(np.abs(mol_a_gh.intor("int1e_ovlp") - mol_ab.intor("int1e_ovlp")))) < 1e-12

    mf_ab, mf_a, mf_b = make_rks(mol_ab, aux_full), make_rks(mol_a, aux_full), make_rks(mol_b, aux_full)
    try:
        e_ab = float(mf_ab.kernel())
        assert mf_ab.converged
        mf_a_gh = make_rks(mol_a_gh, aux_full, shared_df=mf_ab.with_df)
        mf_b_gh = make_rks(mol_b_gh, aux_full, shared_df=mf_ab.with_df)
        e_a_gh, e_b_gh = float(mf_a_gh.kernel()), float(mf_b_gh.kernel())
        e_a_iso, e_b_iso = float(mf_a.kernel()), float(mf_b.kernel())
        assert mf_a_gh.converged and mf_b_gh.converged and mf_a.converged and mf_b.converged

        e_d2_ab, _ = chg_d2_energy_and_grad(atoms)
        e_d2_a, _ = chg_d2_energy_and_grad(atoms_A)
        e_d2_b, _ = chg_d2_energy_and_grad(atoms_B)
        dE_d2_kcal = (e_d2_ab - e_d2_a - e_d2_b) * KCAL_PER_HA

        dft_int_raw = (e_ab - e_a_iso - e_b_iso) * KCAL_PER_HA + dE_d2_kcal
        dft_int_cp = (e_ab - e_a_gh - e_b_gh) * KCAL_PER_HA + dE_d2_kcal
        bsse_kcal = dft_int_cp - dft_int_raw
        assert bsse_kcal > 0.0, f"Non-positive BSSE on {cfg['complex_id']}: {bsse_kcal}"

        e_def_ar = ((e_a_iso + e_d2_a) - float(cfg["E_opt_Ar_Ha"])) * KCAL_PER_HA
        e_def_h2o = ((e_b_iso + e_d2_b) - float(cfg["E_opt_H2O_Ha"])) * KCAL_PER_HA
        e_def_tot = e_def_ar + e_def_h2o
        dft_bind_cp = dft_int_cp + e_def_tot

        # ---- 3. Analytical QTAIM (strictly AE sfx2c1e/x2c-TZVPPall on iodine) ----
        if not has_i:
            dm_init = mf_ab.make_rdm1()
            mf_ab.conv_tol = SCF_CONV_QTAIM
            mf_ab.kernel(dm0=dm_init)
            assert mf_ab.converged
            inter_bcps = _find_intermolecular_bcps(mol_ab, mf_ab.make_rdm1(), atoms, n_monA)
            qtaim_ecp = int(len(mol_ab._ecpbas))
        else:
            inter_bcps, qtaim_ecp = None, 0
    finally:
        _cleanup_df(mf_ab)
        _cleanup_df(mf_a)
        _cleanup_df(mf_b)
        gc.collect()

    if has_i:
        i_bas = load_iodine_x2c_basis()
        ae_bas = {el: (i_bas if el == "I" else BASIS_NAME) for el in uniq_els}
        mol_ae = build_mol(atoms, ae_bas, None)
        exp_nelec = sum(ATOMIC_NUM[a[0]] for a in atoms)
        assert len(mol_ae._ecpbas) == 0 and mol_ae.nelectron == exp_nelec, "All-electron iodine check failed!"
        etb = df.addons.aug_etb(mol_ae, beta=IODINE_ETB_BETA)
        ae_aux = {el: (etb["I"] if el == "I" else AUXBASIS_NAME) for el in uniq_els}
        mf_ae = dft.RKS(mol_ae).density_fit(auxbasis=ae_aux).sfx2c1e()
        mf_ae.xc = XC_NAME
        mf_ae.grids.level = GRIDS_LEVEL
        mf_ae.conv_tol = SCF_CONV_QTAIM
        mf_ae.max_cycle = 140
        mf_ae.max_memory = max_mem
        mf_ae.with_df.max_memory = max_mem
        try:
            mf_ae.kernel()
            assert mf_ae.converged, f"AE sfx2c1e SCF failed on {cfg['complex_id']}"
            inter_bcps = _find_intermolecular_bcps(mol_ae, mf_ae.make_rdm1(), atoms, n_monA)
            qtaim_ecp = int(len(mol_ae._ecpbas))
        finally:
            _cleanup_df(mf_ae)
            del mf_ae, mol_ae
            gc.collect()

    result = {
        "method_version": METHOD_VERSION, "complex_id": cfg["complex_id"],
        "is_all_electron_x2c": bool(has_i), "ecp_monA": int(len(mol_a._ecpbas)),
        "ecp_monB_ghost": int(len(mol_b_gh._ecpbas)), "qtaim_ecp_count": int(qtaim_ecp),
        "SAPT0_Total_kcal": round(sapt_tot, 4), "SAPT0_Elst_kcal": round(sapt_elst, 4),
        "SAPT0_Exch_kcal": round(sapt_exch, 4), "SAPT0_Ind_kcal": round(sapt_ind, 4),
        "SAPT0_Disp_kcal": round(sapt_disp, 4),
        "DFT_Int_Raw_kcal": round(dft_int_raw, 4), "DFT_Int_CP_kcal": round(dft_int_cp, 4),
        "BSSE_kcal": round(bsse_kcal, 4), "DFT_CHG_D2_int_kcal": round(dE_d2_kcal, 4),
        "E_def_Ar_kcal": round(e_def_ar, 4), "E_def_H2O_kcal": round(e_def_h2o, 4),
        "E_def_Total_kcal": round(e_def_tot, 4), "DFT_Bind_CP_kcal": round(dft_bind_cp, 4),
        "E_AB_total_Ha": round(e_ab + e_d2_ab, 8),
        "n_inter_bcps": len(inter_bcps), "inter_bcps": inter_bcps, "elapsed_sec": round(time.time() - t0, 2),
    }
    atomic_write_json(Path(cfg["json_out"]), result)


def run_worker_subprocess(flag: str, cfg: dict, threads: int, scratch_dir: Path):
    scratch_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(Path(__file__).resolve()), flag, json.dumps(cfg)]
    env = os.environ.copy()
    env["PYSCF_TMPDIR"] = str(scratch_dir)
    env["PSI_SCRATCH"] = str(scratch_dir)
    env["TMPDIR"] = str(scratch_dir)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[var] = str(threads)
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    shutil.rmtree(scratch_dir, ignore_errors=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Worker {flag} failed on {cfg.get('task_id') or cfg.get('complex_id')}:\n"
            f"STDOUT:\n{proc.stdout[-1200:]}\nSTDERR:\n{proc.stderr[-3500:]}"
        )


def compute_reduced_inertia_amu_ang2(atoms, idx4, rot_group):
    pts = np.array([[a[1], a[2], a[3]] for a in atoms], dtype=np.float64)
    origin, axis = pts[idx4[2]], unit_vec(pts[idx4[2]] - pts[idx4[1]])
    rot_set, i_top, i_frame = set(rot_group), 0.0, 0.0
    for idx, a in enumerate(atoms):
        v = pts[idx] - origin
        d_perp = v - np.dot(v, axis) * axis
        contrib = ATOMIC_MASS[a[0]] * float(np.dot(d_perp, d_perp))
        if idx in rot_set:
            i_top += contrib
        else:
            i_frame += contrib
    return float((i_top * i_frame) / (i_top + i_frame))


def analyze_torsion_profile(spec, scan_points, opt_mono_atoms):
    e_by_ang = {int(p["phi_deg"]): float(p["E_total_Ha"]) for p in scan_points}
    e_min = min(e_by_ang.values())
    rel_by_ang = {ang: (e - e_min) * KCAL_PER_HA for ang, e in e_by_ang.items()}
    sym_err_180 = abs(rel_by_ang[180] - rel_by_ang[0]) if 180 in rel_by_ang and 0 in rel_by_ang else np.nan
    angs_fit = [0, 15, 30, 45, 60, 75, 90] if spec["sym_180"] else sorted(rel_by_ang.keys())
    harmonics = [0, 2, 4, 6] if spec["sym_180"] else [0, 1, 2, 3, 4, 5, 6]

    rad_fit = np.radians(angs_fit)
    y_fit = np.array([rel_by_ang[a] for a in angs_fit], dtype=np.float64)
    A = np.column_stack([np.cos(k * rad_fit) for k in harmonics])
    coeffs, _, _, _ = np.linalg.lstsq(A, y_fit, rcond=None)
    fit_rmse = float(np.sqrt(np.mean((A @ coeffs - y_fit) ** 2)))

    grid_rad = np.linspace(0.0, 2.0 * math.pi, 3600, endpoint=False)
    v_raw = sum(ck * np.cos(k * grid_rad) for k, ck in zip(harmonics, coeffs))
    v_min_raw = float(np.min(v_raw))
    v_grid = v_raw - v_min_raw
    dphi, rt = 2.0 * math.pi / len(grid_rad), R_GAS_KCAL * TEMP_K

    boltz = np.exp(-v_grid / rt)
    p_grid = boltz / float(np.sum(boltz) * dphi)
    p_cis = float(np.sum(p_grid[(grid_rad < 0.5 * math.pi) | (grid_rad >= 1.5 * math.pi)]) * dphi)
    dg_lock_1well = float(-rt * math.log(max(p_cis, 1e-15)))
    phi_eff_deg = float(math.exp(-float(np.sum(p_grid * np.log(np.maximum(p_grid, 1e-300))) * dphi)) * (180.0 / math.pi))

    i_red = compute_reduced_inertia_amu_ang2(opt_mono_atoms, spec["dih_idx"], spec["rot_group"])
    b_rot_kcal = (HBAR_J_S ** 2) / (2.0 * i_red * AMU_KG * (1e-10 ** 2)) * (NA_MOL / J_PER_KCAL)
    m_vals = np.arange(-100, 101)
    dim = len(m_vals)
    H = np.zeros((dim, dim), dtype=np.float64)
    c_map = dict(zip(harmonics, coeffs))
    H[np.arange(dim), np.arange(dim)] = b_rot_kcal * (m_vals ** 2) + (c_map.get(0, 0.0) - v_min_raw)
    for k, ck in c_map.items():
        if k > 0:
            for idx in range(dim - k):
                H[idx, idx + k] += 0.5 * ck
                H[idx + k, idx] += 0.5 * ck

    evals = np.linalg.eigvalsh(H)
    e0_zpe, e_rel = float(evals[0]), evals - float(evals[0])
    w_qm = np.exp(-e_rel / rt); z_qm = float(np.sum(w_qm))
    ts_qm_kcal = (R_GAS_KCAL * math.log(z_qm) + float(np.sum(e_rel * w_qm) / z_qm) / TEMP_K) * TEMP_K
    evals_free = b_rot_kcal * (m_vals ** 2)
    w_fr = np.exp(-evals_free / rt); z_fr = float(np.sum(w_fr))
    ts_free_kcal = (R_GAS_KCAL * math.log(z_fr) + float(np.sum(evals_free * w_fr) / z_fr) / TEMP_K) * TEMP_K

    barrier_kcal = float(np.max(v_grid))
    b_phi = float(np.degrees(grid_rad[int(np.argmax(v_grid))]))
    if b_phi > 180.0:
        b_phi = 360.0 - b_phi
    k_eyring = (KB_J_K * TEMP_K / H_PLANCK_J_S) * math.exp(-barrier_kcal / rt)

    return {
        "scan_id": spec["scan_id"], "substituent": spec["substituent"], "rotor_name": spec["rotor_name"],
        "n_scan_pts": len(scan_points), "I_red_amu_A2": round(i_red, 4), "B_rot_cm1": round(b_rot_kcal * 349.755088, 4),
        "Fourier_RMSE_kcal": round(fit_rmse, 4), "E_0deg_kcal": round(rel_by_ang[0], 4),
        "E_90deg_kcal": round(rel_by_ang[90], 4), "E_180deg_kcal": round(rel_by_ang[180], 4),
        "dE_180_minus_0_kcal": round(float(rel_by_ang[180] - rel_by_ang[0]), 4),
        "Barrier_dE_ddagger_kcal": round(barrier_kcal, 4), "Barrier_phi_deg": round(b_phi, 1),
        "P_cis_300K_pct": round(100.0 * p_cis, 2), "P_trans_300K_pct": round(100.0 * (1.0 - p_cis), 2),
        "Eff_angle_deg_300K": round(phi_eff_deg, 1), "ZPE_1D_kcal": round(e0_zpe, 4),
        "TS_tors_QM_300K_kcal": round(ts_qm_kcal, 4), "TS_free_rotor_300K_kcal": round(ts_free_kcal, 4),
        "minus_TdS_lock_vs_4Cl_kcal": round(ts_qm_kcal, 4), "dG_lock_1well_kcal": round(dg_lock_1well, 4),
        "k_Eyring_300K_s1": float(f"{k_eyring:.3e}"), "sym_check_180_vs_0_kcal": round(sym_err_180, 4) if spec["sym_180"] else np.nan,
    }


def measure_water_geometry(atoms, n_monA, spec):
    pts = np.array([[a[1], a[2], a[3]] for a in atoms], dtype=np.float64)
    pO_w, pH1_w, pH2_w = pts[n_monA], pts[n_monA + 1], pts[n_monA + 2]
    min_inter = float(np.min(np.linalg.norm(pts[:n_monA, None, :] - pts[None, n_monA:, :], axis=2)))
    mode = spec["mode"]
    if mode in ("ether_O", "cn_hb"):
        pX = pts[spec["idx_O"] if mode == "ether_O" else spec["idx_N"]]
        lbl = "O_OMe" if mode == "ether_O" else "N_CN"
        d_xo = float(np.linalg.norm(pO_w - pX))
        d_h1, d_h2 = float(np.linalg.norm(pH1_w - pX)), float(np.linalg.norm(pH2_w - pX))
        pH_near = pH1_w if d_h1 <= d_h2 else pH2_w
        d_xh = min(d_h1, d_h2)
        ang = math.degrees(math.acos(np.clip(np.dot(unit_vec(pX - pH_near), unit_vec(pO_w - pH_near)), -1.0, 1.0)))
        return d_xo, d_xh, ang, min_inter, f"{lbl}..Ow={d_xo:.3f}A, {lbl}..Hw={d_xh:.3f}A, ang({lbl}..H-O)={ang:.1f}deg"
    elif mode in ("hal_xb", "hal_hb", "f_hb"):
        pX, pC = pts[spec["idx_X"]], pts[spec["idx_Car"]]
        d_xo = float(np.linalg.norm(pO_w - pX))
        d_xh = min(float(np.linalg.norm(pH1_w - pX)), float(np.linalg.norm(pH2_w - pX)))
        ang = math.degrees(math.acos(np.clip(np.dot(unit_vec(pC - pX), unit_vec(pO_w - pX)), -1.0, 1.0)))
        el = atoms[spec["idx_X"]][0]
        return d_xo, d_xh, ang, min_inter, f"{el}..Ow={d_xo:.3f}A, {el}..Hw={d_xh:.3f}A, ang(C-{el}..Ow)={ang:.1f}deg"
    elif mode == "cf3_hb":
        f_pts = [pts[i] for i in spec["f_idxs"]]
        d_xo = min(float(np.linalg.norm(pO_w - pf)) for pf in f_pts)
        d_xh = min(min(float(np.linalg.norm(pH1_w - pf)), float(np.linalg.norm(pH2_w - pf))) for pf in f_pts)
        pC, pCar = pts[spec["idx_Ccf3"]], pts[spec["idx_Car"]]
        ang = math.degrees(math.acos(np.clip(np.dot(unit_vec(pCar - pC), unit_vec(pO_w - pC)), -1.0, 1.0)))
        return d_xo, d_xh, ang, min_inter, f"min(F..Ow)={d_xo:.3f}A, min(F..Hw)={d_xh:.3f}A, min_inter={min_inter:.3f}A"
    elif mode == "pi_ring":
        rc = pts[spec["ring_idx"]].mean(axis=0)
        d_xo = float(np.linalg.norm(pO_w - rc))
        d_xh = min(float(np.linalg.norm(pH1_w - rc)), float(np.linalg.norm(pH2_w - rc)))
        return d_xo, d_xh, np.nan, min_inter, f"ring_c..Ow={d_xo:.3f}A, ring_c..Hw={d_xh:.3f}A, min_inter={min_inter:.3f}A"
    else:
        pX = pts[spec["idx_Cme"]]
        d_xo = float(np.linalg.norm(pO_w - pX))
        d_xh = min(float(np.linalg.norm(pO_w - pts[i])) for i in range(n_monA) if atoms[i][0] == "H")
        return d_xo, d_xh, np.nan, min_inter, f"Cme..Ow={d_xo:.3f}A, min(H_Ar..Ow)={d_xh:.3f}A, min_inter={min_inter:.3f}A"


def main():
    t_start = time.time()
    n_workers = int(os.environ.get("B5_WORKERS", "4"))
    n_threads = int(os.environ.get("B5_THREADS", "2"))
    mem_mb = 3200 if n_workers >= 4 else 5500

    g_err = verify_chg_d2_grad()
    print(f"[PRE-CHECK] Analytical CHG-D2 gradient verified vs finite-diff: max_err = {g_err:.2e} Ha/Bohr [OK]", flush=True)
    for d in (OUT_DIR, CACHE_MONO_DIR, CACHE_5A_DIR, CACHE_5B_OPT_DIR, CACHE_5B_ANA_DIR, STRUCT_5A_DIR, STRUCT_5B_DIR, LOG_DIR, RAM_SCRATCH_ROOT):
        d.mkdir(parents=True, exist_ok=True)
    shm_free = shutil.disk_usage("/dev/shm").free / (1024 ** 3)
    print(f"=== BLOCK 5: 4-OCH3 Rotor (5A) & 9-Ligand Hydration Matrix (5B) | {n_workers}x{n_threads}t | /dev/shm free={shm_free:.1f} GiB ===", flush=True)

    # ---- PHASE 0: Isolated H2O & all 9 aryl monomers ----
    print(f"\n--- Phase 0: Standardizing isolated H2O & {len(MONOMER_FILES)} monomers (PySCF wB97X-D/def2-TZVPD + CHG-D2) ---", flush=True)
    mono_jobs = [("H2O", initial_h2o_atoms())] + [(k, read_xyz(p)) for k, p in MONOMER_FILES.items()]
    opt_monomers = {}

    def run_mono_job(item):
        key, init_atoms = item
        safe = key.replace(",", "").replace("-", "")
        cf = CACHE_MONO_DIR / f"mono_{safe}.json"
        if cf.exists():
            data = json.loads(cf.read_text(encoding="utf-8"))
            if data.get("method_version") == METHOD_VERSION:
                return key, data, True
        cfg = {
            "task_id": f"mono_{safe}", "atoms": init_atoms, "threads": n_threads, "max_memory_mb": mem_mb,
            "maxiter": 60, "flat_pes": False, "scratch_dir": str(RAM_SCRATCH_ROOT / f"m_{safe}_{os.getpid()}"),
            "json_out": str(cf), "xyz_out": str(STRUCT_5B_DIR / f"opt_monomer_{safe}.xyz"),
        }
        run_worker_subprocess("--worker-opt", cfg, n_threads, Path(cfg["scratch_dir"]))
        return key, json.loads(cf.read_text(encoding="utf-8")), False

    pool = ThreadPoolExecutor(max_workers=n_workers)
    try:
        for fut in as_completed([pool.submit(run_mono_job, j) for j in mono_jobs]):
            k, res, cached = fut.result()
            opt_monomers[k] = res
            tag = "CACHE " if cached else f"{res['elapsed_sec']:5.1f}s ({res['n_steps']:2d} st)"
            print(f"  [MONO] {k:8s} ({tag}) | E_tot = {res['E_total_Ha']:.8f} Ha", flush=True)
    except Exception:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)

    # ---- PHASE 5A: 4-OCH3 relaxed torsion scan (8 points, cached) ----
    spec_5a = TORSION_SPECS[0]
    sid = spec_5a["scan_id"]
    e_ref0 = opt_monomers[spec_5a["monomer_key"]]["E_total_Ha"]
    angle_queue = sorted(spec_5a["angles"], key=lambda a: (a in (0, 180), -abs(a - 60)))
    print(f"\n--- Phase 5A: Relaxed Torsion Scan {sid} ({len(angle_queue)} points, {n_workers}x{n_threads}t /dev/shm) ---", flush=True)

    def run_5a_point(phi):
        cf = CACHE_5A_DIR / f"{sid}_phi{phi:03d}.json"
        if cf.exists():
            data = json.loads(cf.read_text(encoding="utf-8"))
            if data.get("method_version") == METHOD_VERSION:
                return phi, data, True
        start_atoms = rotate_group_to_dihedral(opt_monomers[spec_5a["monomer_key"]]["atoms"], spec_5a["dih_idx"], spec_5a["rot_group"], float(phi))
        cfg = {
            "task_id": f"{sid}_phi{phi:03d}", "atoms": start_atoms, "threads": n_threads, "max_memory_mb": mem_mb,
            "maxiter": 85, "flat_pes": False, "constrain_dihedral": {"idx4": spec_5a["dih_idx"], "phi_deg": float(phi)},
            "scratch_dir": str(RAM_SCRATCH_ROOT / f"s5a_{sid}_{phi}_{os.getpid()}"),
            "json_out": str(cf), "xyz_out": str(STRUCT_5A_DIR / f"{sid}_phi{phi:03d}.xyz"),
        }
        run_worker_subprocess("--worker-opt", cfg, n_threads, Path(cfg["scratch_dir"]))
        return phi, json.loads(cf.read_text(encoding="utf-8")), False

    pts_5a = []
    pool = ThreadPoolExecutor(max_workers=n_workers)
    try:
        for done_i, fut in enumerate(as_completed([pool.submit(run_5a_point, phi) for phi in angle_queue]), 1):
            phi, data, cached = fut.result()
            pts_5a.append({"phi_deg": phi, **data})
            de0 = (data["E_total_Ha"] - e_ref0) * KCAL_PER_HA
            tag = "CACHE " if cached else f"{data['elapsed_sec']:5.1f}s ({data['n_steps']:2d} st)"
            print(f"  [5A {done_i:02d}/{len(angle_queue):02d}] {sid:12s} phi={phi:3d} deg | {tag} | dE={de0:+6.3f} kcal/mol", flush=True)
    except Exception:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)

    pts_5a.sort(key=lambda x: int(x["phi_deg"]))
    e_min = min(p["E_total_Ha"] for p in pts_5a)
    e0 = next(p["E_total_Ha"] for p in pts_5a if int(p["phi_deg"]) == 0)
    df_5a_raw = pd.DataFrame([{
        "scan_id": sid, "substituent": spec_5a["substituent"], "rotor_name": spec_5a["rotor_name"],
        "phi_target_deg": int(p["phi_deg"]), "phi_actual_deg": round(float(p["dihedral_actual_deg"]), 3),
        "E_elec_Ha": round(float(p["E_elec_Ha"]), 8), "E_d2_Ha": round(float(p["E_d2_Ha"]), 8),
        "E_total_Ha": round(float(p["E_total_Ha"]), 8), "dE_vs_min_kcal": round((p["E_total_Ha"] - e_min) * KCAL_PER_HA, 4),
        "dE_vs_0deg_kcal": round((p["E_total_Ha"] - e0) * KCAL_PER_HA, 4), "opt_steps": int(p["n_steps"]),
    } for p in pts_5a])
    df_5a_thermo = pd.DataFrame([
        analyze_torsion_profile(spec_5a, pts_5a, opt_monomers[spec_5a["monomer_key"]]["atoms"]),
        {
            "scan_id": "4Cl_rigid_ref", "substituent": "4-Cl", "rotor_name": "Rigid C-Cl (no torsion)",
            "n_scan_pts": 0, "I_red_amu_A2": 0.0, "B_rot_cm1": np.nan, "Fourier_RMSE_kcal": 0.0,
            "E_0deg_kcal": 0.0, "E_90deg_kcal": np.nan, "E_180deg_kcal": np.nan, "dE_180_minus_0_kcal": 0.0,
            "Barrier_dE_ddagger_kcal": np.nan, "Barrier_phi_deg": np.nan, "P_cis_300K_pct": 100.0, "P_trans_300K_pct": 0.0,
            "Eff_angle_deg_300K": 0.0, "ZPE_1D_kcal": 0.0, "TS_tors_QM_300K_kcal": 0.0, "TS_free_rotor_300K_kcal": 0.0,
            "minus_TdS_lock_vs_4Cl_kcal": 0.0, "dG_lock_1well_kcal": 0.0, "k_Eyring_300K_s1": np.nan, "sym_check_180_vs_0_kcal": np.nan,
        },
    ])
    df_5a_raw.to_csv(OUT_DIR / "Block5A_Torsion_Scans_Raw.csv", index=False)
    df_5a_thermo.to_csv(OUT_DIR / "Block5A_Torsion_Thermodynamics_300K.csv", index=False)

    # ---- PHASE 5B: All 12 Hydration Complexes (4x2t) ----
    print(f"\n--- Phase 5B: Full 9-Ligand Hydration Matrix ({len(WATER_COMPLEX_SPECS)} complexes, {n_workers}x{n_threads}t /dev/shm) ---", flush=True)
    water_opt_res = {}

    def run_water_opt(spec):
        cid = spec["complex_id"]
        cf = CACHE_5B_OPT_DIR / f"opt_{cid}.json"
        if cf.exists():
            data = json.loads(cf.read_text(encoding="utf-8"))
            if data.get("method_version") == METHOD_VERSION:
                return cid, data, True
        init_atoms = build_water_complex_initial(opt_monomers[spec["monomer_key"]]["atoms"], opt_monomers["H2O"]["atoms"], spec)
        cfg = {
            "task_id": f"opt_{cid}", "atoms": init_atoms, "threads": n_threads, "max_memory_mb": mem_mb,
            "maxiter": 90, "flat_pes": True, "scratch_dir": str(RAM_SCRATCH_ROOT / f"wopt_{cid}_{os.getpid()}"),
            "json_out": str(cf), "xyz_out": str(STRUCT_5B_DIR / f"{cid}_opt.xyz"),
        }
        run_worker_subprocess("--worker-opt", cfg, n_threads, Path(cfg["scratch_dir"]))
        return cid, json.loads(cf.read_text(encoding="utf-8")), False

    pool = ThreadPoolExecutor(max_workers=n_workers)
    try:
        for fut in as_completed([pool.submit(run_water_opt, s) for s in WATER_COMPLEX_SPECS]):
            cid, res, cached = fut.result()
            water_opt_res[cid] = res
            spec = next(s for s in WATER_COMPLEX_SPECS if s["complex_id"] == cid)
            _, _, _, _, gdesc = measure_water_geometry(res["atoms"], len(opt_monomers[spec["monomer_key"]]["atoms"]), spec)
            tag = "CACHE " if cached else f"{res['elapsed_sec']:5.1f}s ({res['n_steps']:2d} st)"
            print(f"  [5B-OPT] {cid:14s} ({tag}) | {gdesc}", flush=True)
    except Exception:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)

    water_ana_res = {}

    def run_water_ana(spec):
        cid = spec["complex_id"]
        cf = CACHE_5B_ANA_DIR / f"ana_{cid}.json"
        if cf.exists():
            data = json.loads(cf.read_text(encoding="utf-8"))
            if data.get("method_version") == METHOD_VERSION:
                return cid, data, True
        opt_d, mono_d = water_opt_res[cid], opt_monomers[spec["monomer_key"]]
        cfg = {
            "complex_id": cid, "atoms": opt_d["atoms"], "n_monA": len(mono_d["atoms"]),
            "E_opt_Ar_Ha": mono_d["E_total_Ha"], "E_opt_H2O_Ha": opt_monomers["H2O"]["E_total_Ha"],
            "threads": n_threads, "max_memory_mb": mem_mb,
            "scratch_dir": str(RAM_SCRATCH_ROOT / f"wana_{cid}_{os.getpid()}"), "json_out": str(cf),
        }
        run_worker_subprocess("--worker-water", cfg, n_threads, Path(cfg["scratch_dir"]))
        return cid, json.loads(cf.read_text(encoding="utf-8")), False

    pool = ThreadPoolExecutor(max_workers=n_workers)
    try:
        for fut in as_completed([pool.submit(run_water_ana, s) for s in WATER_COMPLEX_SPECS]):
            cid, res, cached = fut.result()
            water_ana_res[cid] = res
            tag = "CACHE " if cached else f"{res['elapsed_sec']:5.1f}s"
            ae = "X2C-AE" if res.get("is_all_electron_x2c", False) else "TZVPD "
            top = res["inter_bcps"][0] if res["inter_bcps"] else None
            bstr = f"{top['pair_label']} rho={top['rho_au']:.4f} |V|/G={top['absV_over_G']:.3f}" if top else "NO_BCP"
            print(
                f"  [5B-ANA] {cid:14s} [{ae}] ({tag}) | SAPT0={res['SAPT0_Total_kcal']:+6.2f} | "
                f"DFT_CP={res['DFT_Int_CP_kcal']:+6.2f} (Bind={res['DFT_Bind_CP_kcal']:+6.2f}, BSSE={res['BSSE_kcal']:+.2f}) | {bstr}",
                flush=True,
            )
    except Exception:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)

    shutil.rmtree(RAM_SCRATCH_ROOT, ignore_errors=True)

    sum_5b_rows, bcp_5b_rows, max_grad_5b, max_qtaim_ecp, max_ghost_ecp = [], [], 0.0, 0, 0
    for spec in WATER_COMPLEX_SPECS:
        cid = spec["complex_id"]
        opt_d, ana_d = water_opt_res[cid], water_ana_res[cid]
        d_xo, d_xh, ang, min_inter, _ = measure_water_geometry(opt_d["atoms"], len(opt_monomers[spec["monomer_key"]]["atoms"]), spec)
        ibcps = ana_d["inter_bcps"]
        top = ibcps[0] if ibcps else None
        max_qtaim_ecp = max(max_qtaim_ecp, int(ana_d.get("qtaim_ecp_count", 0)))
        max_ghost_ecp = max(max_ghost_ecp, int(ana_d.get("ecp_monB_ghost", 0)))
        for rk, b in enumerate(ibcps, 1):
            max_grad_5b = max(max_grad_5b, float(b["grad_norm_au"]))
            bcp_5b_rows.append({"complex_id": cid, "substituent": spec["substituent"], "motif": spec["motif"], "bcp_rank": rk, **b})
        sum_5b_rows.append({
            "complex_id": cid, "substituent": spec["substituent"], "motif": spec["motif"],
            "is_all_electron_x2c": bool(ana_d.get("is_all_electron_x2c", False)),
            "ecp_monB_ghost": int(ana_d.get("ecp_monB_ghost", 0)),
            "qtaim_ecp_count": int(ana_d.get("qtaim_ecp_count", 0)),
            "d_X_Ow_A": round(d_xo, 4), "d_X_Hw_or_HAr_Ow_A": round(d_xh, 4),
            "key_angle_deg": round(ang, 2) if not np.isnan(ang) else np.nan,
            "min_inter_A": round(min_inter, 4), "opt_steps": int(opt_d["n_steps"]),
            "SAPT0_Total_kcal": ana_d["SAPT0_Total_kcal"], "SAPT0_Elst_kcal": ana_d["SAPT0_Elst_kcal"],
            "SAPT0_Exch_kcal": ana_d["SAPT0_Exch_kcal"], "SAPT0_Ind_kcal": ana_d["SAPT0_Ind_kcal"],
            "SAPT0_Disp_kcal": ana_d["SAPT0_Disp_kcal"],
            "DFT_Int_Raw_kcal": ana_d["DFT_Int_Raw_kcal"], "DFT_Int_CP_kcal": ana_d["DFT_Int_CP_kcal"],
            "BSSE_kcal": ana_d["BSSE_kcal"], "E_def_Ar_kcal": ana_d["E_def_Ar_kcal"],
            "E_def_H2O_kcal": ana_d["E_def_H2O_kcal"], "E_def_Total_kcal": ana_d["E_def_Total_kcal"],
            "DFT_Bind_CP_kcal": ana_d["DFT_Bind_CP_kcal"],
            "n_inter_bcps": len(ibcps), "primary_bcp_pair": top["pair_label"] if top else "NONE",
            "rho_BCP_au": round(top["rho_au"], 6) if top else np.nan,
            "lap_rho_BCP_au": round(top["lap_rho_au"], 6) if top else np.nan,
            "H_BCP_au": round(top["H_au"], 6) if top else np.nan,
            "absV_over_G": round(top["absV_over_G"], 4) if top else np.nan,
            "sum_rho_inter_au": round(sum(b["rho_au"] for b in ibcps), 6),
            "max_bcp_grad_au": float(f"{max((b['grad_norm_au'] for b in ibcps), default=0.0):.3e}"),
        })

    df_5b_sum = pd.DataFrame(sum_5b_rows)
    df_5b_bcp = pd.DataFrame(bcp_5b_rows)
    df_5b_sum.to_csv(OUT_DIR / "Block5B_Hydration_Main_Summary.csv", index=False)
    df_5b_bcp.to_csv(OUT_DIR / "Block5B_Hydration_All_Intermolecular_BCPs.csv", index=False)

    r_val = float(np.corrcoef(df_5b_sum["SAPT0_Total_kcal"], df_5b_sum["DFT_Int_CP_kcal"])[0, 1])
    mae_val = float(np.mean(np.abs(df_5b_sum["SAPT0_Total_kcal"] - df_5b_sum["DFT_Int_CP_kcal"])))
    stats = {
        "method_version": METHOD_VERSION, "parallel_config": f"{n_workers}x{n_threads}t",
        "chg_d2_grad_check_max_err_Ha_Bohr": float(f"{g_err:.3e}"),
        "n_torsion_scans": len(TORSION_SPECS), "n_torsion_points": len(df_5a_raw),
        "n_hydration_complexes": len(df_5b_sum),
        "sapt0_vs_dftcp_pearson_r": round(r_val, 4), "sapt0_vs_dftcp_mae_kcal": round(mae_val, 4),
        "all_hydration_bsse_positive": bool((df_5b_sum["BSSE_kcal"] > 0).all()),
        "all_hydration_edef_nonneg": bool((df_5b_sum["E_def_Total_kcal"] >= -1e-3).all()),
        "max_ecp_monB_ghost": int(max_ghost_ecp), "max_qtaim_ecp_count": int(max_qtaim_ecp),
        "max_qtaim_grad_norm_au": float(f"{max_grad_5b:.3e}"),
        "all_qtaim_grad_below_1e8": bool(max_grad_5b < 1e-8),
        "elapsed_minutes": round((time.time() - t_start) / 60.0, 2),
    }
    atomic_write_json(OUT_DIR / "block5_summary_stats.json", stats)

    zip_path = BASE_DIR / "Block5_Methoxy_Water_Results.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in (
            "Block5A_Torsion_Scans_Raw.csv", "Block5A_Torsion_Thermodynamics_300K.csv",
            "Block5B_Hydration_Main_Summary.csv", "Block5B_Hydration_All_Intermolecular_BCPs.csv",
            "block5_summary_stats.json",
        ):
            zf.write(OUT_DIR / fn, arcname=fn)
        for spec in WATER_COMPLEX_SPECS:
            xyz = STRUCT_5B_DIR / f"{spec['complex_id']}_opt.xyz"
            if xyz.exists():
                zf.write(xyz, arcname=f"opt_water_xyz/{xyz.name}")

    print(f"\n=== BLOCK 5 (FULL 9-LIGAND MATRIX) COMPLETE IN {(time.time() - t_start) / 60.0:.1f} MIN ===", flush=True)
    print("\n--- 5B Hydration Matrix (12 complexes: SAPT0 + DFT-CP + QTAIM) ---")
    print(df_5b_sum[["complex_id", "d_X_Ow_A", "SAPT0_Total_kcal", "DFT_Int_CP_kcal", "DFT_Bind_CP_kcal", "BSSE_kcal", "primary_bcp_pair", "rho_BCP_au", "absV_over_G"]].to_string(index=False))
    print(f"\nPearson r(SAPT0, DFT-CP) = {r_val:.4f} | MAE = {mae_val:.3f} kcal/mol | Archive: {zip_path}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker-opt":
        run_pyscf_opt_worker(sys.argv[2])
    elif len(sys.argv) == 3 and sys.argv[1] == "--worker-water":
        run_water_analysis_worker(sys.argv[2])
    else:
        main()
