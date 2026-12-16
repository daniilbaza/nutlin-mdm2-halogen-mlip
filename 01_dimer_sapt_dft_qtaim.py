#!/usr/bin/env python3
"""
Module 1: Quantum-Mechanical Dimer Analysis for MDM2-Nutlin Complexes
Methods:
  1. Canonical SAPT0 / def2-SVPD across Pocket_MD, IsoDist_180, and Ideal_180_Opt regimes
     (plus 300 K Boltzmann methyl-rotor averaging for 4-CH3 and C6F5I reference).
  2. Counterpoise BSSE-corrected wB97X-D / def2-TZVPD interaction energies
     (exact 4-center analytical integrals for ECP-28 iodine complexes).
  3. Exact analytical QTAIM Bader topology (GTOval_sph_deriv2 + 28e EDF core restoration
     on iodine) and 3D Non-Covalent Interaction (NCI / RDG) cube generation.
"""

import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd

KCAL_PER_HA = 627.5094740631
KB_KCAL = 0.001987204259  # kcal/(mol*K)
TEMP_K = 300.0

BASE_DIR = Path(__file__).resolve().parent
WORK_DIR = BASE_DIR / "results_module1"
SCRATCH_DIR = BASE_DIR / "psi4_scratch"
WORK_DIR.mkdir(parents=True, exist_ok=True)
SCRATCH_DIR.mkdir(parents=True, exist_ok=True)

N_THREADS = min(12, os.cpu_count() or 8)

# DFT-optimized (wB97X-D/def2-TZVPD) monomer coordinates: substituent tip at (0,0,0), C_ipso->X along +Z
MONOMER_COORDS = {
    "4-F": [
        ["C", 0.0163, 0.0, -5.6189], ["C", 0.0031, 0.0, -4.1155], ["C", 1.1963, 0.0, -3.3973],
        ["C", 1.2074, 0.0, -2.0130], ["C", 0.0000, 0.0, -1.3428], ["F", 0.0000, 0.0, 0.0000],
        ["C", -1.2032, 0.0, -2.0144], ["C", -1.1890, 0.0, -3.4020], ["H", -0.9955, 0.0, -6.0238],
        ["H", 0.5328, 0.8801, -6.0076], ["H", 0.5328, -0.8801, -6.0076], ["H", 2.1396, 0.0, -3.9315],
        ["H", 2.1331, 0.0, -1.4532], ["H", -2.1307, 0.0, -1.4576], ["H", -2.1315, 0.0, -3.9370],
    ],
    "4-Cl": [
        ["C", 0.0168, 0.0, -6.0276], ["C", 0.0030, 0.0, -4.5251], ["C", 1.1956, 0.0, -3.8067],
        ["C", 1.2049, 0.0, -2.4231], ["C", 0.0000, 0.0, -1.7398], ["Cl", 0.0000, 0.0, 0.0000],
        ["C", -1.2008, 0.0, -2.4243], ["C", -1.1883, 0.0, -3.8112], ["H", -0.9943, 0.0, -6.4338],
        ["H", 0.5347, 0.8798, -6.4143], ["H", 0.5347, -0.8798, -6.4143], ["H", 2.1396, 0.0, -4.3395],
        ["H", 2.1377, 0.0, -1.8760], ["H", -2.1354, 0.0, -1.8803], ["H", -2.1314, 0.0, -4.3449],
    ],
    "4-Br": [
        ["C", 0.0145, 0.0, -6.1831], ["C", 0.0015, 0.0, -4.6810], ["C", 1.1946, 0.0, -3.9635],
        ["C", 1.2047, 0.0, -2.5799], ["C", 0.0000, 0.0, -1.8958], ["Br", 0.0000, 0.0, 0.0000],
        ["C", -1.2012, 0.0, -2.5798], ["C", -1.1895, 0.0, -3.9668], ["H", -0.9966, 0.0, -6.5888],
        ["H", 0.5325, 0.8797, -6.5697], ["H", 0.5325, -0.8797, -6.5697], ["H", 2.1383, 0.0, -4.4967],
        ["H", 2.1403, 0.0, -2.0378], ["H", -2.1379, 0.0, -2.0398], ["H", -2.1330, 0.0, -4.4997],
    ],
    "4-I": [
        ["C", 0.0060, 0.0, -6.3750], ["C", -0.0036, 0.0, -4.8737], ["C", 1.1910, 0.0, -4.1592],
        ["C", 1.2028, 0.0, -2.7758], ["C", 0.0000, 0.0, -2.0859], ["I", 0.0000, 0.0, 0.0000],
        ["C", -1.2014, 0.0, -2.7716], ["C", -1.1935, 0.0, -4.1582], ["H", -1.0064, 0.0, -6.7776],
        ["H", 0.5235, 0.8801, -6.7617], ["H", 0.5235, -0.8801, -6.7617], ["H", 2.1343, 0.0, -4.6937],
        ["H", 2.1430, 0.0, -2.2407], ["H", -2.1405, 0.0, -2.2347], ["H", -2.1384, 0.0, -4.6887],
    ],
    "4-CH3": [
        ["C", 0.0494, 0.0, -5.8292], ["C", 0.0239, 0.0, -4.3264], ["C", 1.2102, 0.0, -3.5957],
        ["C", 1.1985, 0.0, -2.2135], ["C", 0.0000, 0.0, -1.5030], ["C", 0.0000, 0.0, 0.0000],
        ["C", -1.1811, 0.0, -2.2304], ["C", -1.1694, 0.0, -3.6192], ["H", -0.9593, 0.0, -6.2427],
        ["H", 0.5700, 0.8799, -6.2133], ["H", 0.5700, -0.8799, -6.2133], ["H", 2.1591, 0.0, -4.1214],
        ["H", 2.1384, 0.0, -1.6718], ["H", -1.0155, 0.0, 0.3963], ["H", 0.5140, -0.8799, 0.3929],
        ["H", 0.5140, 0.8799, 0.3929], ["H", -2.1307, 0.0, -1.7067], ["H", -2.1099, 0.0, -4.1589],
    ],
    "4-CN": [
        ["C", 0.0159, 0.0, -6.8774], ["C", 0.0017, 0.0, -5.3762], ["C", 1.1980, 0.0, -4.6612],
        ["C", 1.2060, 0.0, -3.2809], ["C", 0.0000, 0.0, -2.5816], ["C", -0.0002, 0.0, -1.1490],
        ["N", 0.0000, 0.0, 0.0000], ["C", -1.2025, 0.0, -3.2811], ["C", -1.1928, 0.0, -4.6648],
        ["H", -0.9940, 0.0, -7.2861], ["H", 0.5368, 0.8797, -7.2604], ["H", 0.5368, -0.8797, -7.2604],
        ["H", 2.1395, 0.0, -5.1980], ["H", 2.1411, 0.0, -2.7366], ["H", -2.1388, 0.0, -2.7389],
        ["H", -2.1339, 0.0, -5.2013],
    ],
    "4-CF3": [
        ["C", 0.0419, -0.1264, -5.7955], ["C", 0.0190, -0.0857, -4.2947], ["C", 1.2094, -0.0417, -3.5724],
        ["C", 1.2059, 0.0000, -2.1916], ["C", 0.0000, 0.0000, -1.5025], ["C", 0.0000, 0.0000, 0.0000],
        ["F", -1.1362, 0.4952, 0.5085], ["F", 0.1368, -1.2429, 0.4965], ["F", 1.0087, 0.7264, 0.5036],
        ["C", -1.1929, -0.0463, -2.2041], ["C", -1.1774, -0.0877, -3.5893], ["H", -0.9653, -0.1698, -6.2084],
        ["H", 0.5358, 0.7588, -6.2010], ["H", 0.5923, -0.9989, -6.1527], ["H", 2.1548, -0.0376, -4.1024],
        ["H", 2.1405, 0.0377, -1.6476], ["H", -2.1353, -0.0450, -1.6733], ["H", -2.1160, -0.1198, -4.1293],
    ],
    # IUPAC positive control for incipient-covalency charge transfer (H(r) < 0, |V|/G > 1)
    "C6F5I_Ref": [
        ["F", 0.0000, 0.0, -6.2738], ["C", 0.0000, 0.0, -4.9175], ["C", 1.2117, 0.0, -4.2179],
        ["F", 2.3859, 0.0, -4.8968], ["C", 1.2130, 0.0, -2.8183], ["F", 2.3923, 0.0, -2.1477],
        ["C", 0.0000, 0.0, -2.1152], ["I", 0.0000, 0.0, 0.0000], ["C", -1.2130, 0.0, -2.8183],
        ["F", -2.3923, 0.0, -2.1477], ["C", -1.2117, 0.0, -4.2179], ["F", -2.3859, 0.0, -4.8968],
    ],
}

# Trans-N-methylacetamide modeling the His96(C=O)-Arg97(NH) peptide bond
NMA_CANON = [
    ["C", -1.2756, -0.0174, 2.0253], ["C", 0.0000, 0.0000, 1.2264], ["O", 0.0000, 0.0000, 0.0000],
    ["N", 1.1433, 0.0000, 1.9930], ["C", 2.4445, -0.0802, 1.3788], ["H", -1.0993, 0.2469, 3.0717],
    ["H", -1.9725, 0.7116, 1.6023], ["H", -1.7138, -1.0176, 1.9783], ["H", 1.0671, -0.2089, 2.9796],
    ["H", 3.1927, 0.2425, 2.1064], ["H", 2.4869, 0.5575, 0.4917], ["H", 2.6316, -1.1180, 1.0907],
]

# (d_XO_A, theta1_Deg, theta2_Deg, sum_vdW_A)
DIMER_SPECS = {
    "4-F":       (3.041, 142.9, 110.8, 2.99),
    "4-Cl":      (3.278, 138.7, 111.1, 3.27),
    "4-Br":      (3.335, 135.9, 112.2, 3.37),
    "4-I":       (3.451, 134.5, 112.3, 3.50),
    "4-CH3":     (3.348, 136.0, 117.2, 3.22),
    "4-CN":      (3.150, 138.0, 112.0, 3.07),
    "4-CF3":     (3.850, 136.0, 115.0, 3.50),
    "C6F5I_Ref": (2.800, 180.0, 120.0, 3.50),
}

PSI4_WORKER = r"""import json
import sys
import psi4

KCAL = 627.5094740631
cfg = json.loads(sys.argv[1])

psi4.core.IOManager.shared_object().set_default_path(cfg["scratch_dir"])
psi4.set_num_threads(int(cfg["threads"]))
psi4.set_memory("16 GB")
psi4.core.set_output_file(cfg["out_log"], False)

mol = psi4.geometry(cfg["geom_str"])

if cfg["task"] == "sapt0":
    psi4.set_options({
        "basis": "def2-svpd",
        "df_basis_scf": "def2-universal-jkfit",
        "df_basis_sapt": "def2-tzvpp-ri",
        "scf_type": "df",
        "freeze_core": False,
    })
    psi4.energy("sapt0", molecule=mol)
    out = {
        "SAPT0_Total_kcal": float(psi4.variable("SAPT0 TOTAL ENERGY")) * KCAL,
        "SAPT0_Elst_kcal":  float(psi4.variable("SAPT0 ELST ENERGY"))  * KCAL,
        "SAPT0_Exch_kcal":  float(psi4.variable("SAPT0 EXCH ENERGY"))  * KCAL,
        "SAPT0_Ind_kcal":   float(psi4.variable("SAPT0 IND ENERGY"))   * KCAL,
        "SAPT0_Disp_kcal":  float(psi4.variable("SAPT0 DISP ENERGY"))  * KCAL,
    }
    with open(cfg["json_out"], "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

elif cfg["task"] == "dft_cp":
    has_iodine = any(line.strip().startswith("I ") for line in cfg["geom_str"].splitlines())
    # Exact 4-center analytical integrals for ECP-28 iodine prevent JKFIT core collapse
    opts = {
        "basis": "def2-tzvpd",
        "scf_type": "direct" if has_iodine else "df",
        "e_convergence": 1e-7,
        "d_convergence": 1e-7,
    }
    if not has_iodine:
        opts["df_basis_scf"] = "def2-universal-jkfit"
    psi4.set_options(opts)
    psi4.energy("wb97x-d", molecule=mol, bsse_type=["cp", "nocp"])
    cp_kcal  = float(psi4.variable("CP-CORRECTED INTERACTION ENERGY")) * KCAL
    raw_kcal = float(psi4.variable("NOCP-CORRECTED INTERACTION ENERGY")) * KCAL
    out = {
        "DFT_Method": "wB97X-D/def2-TZVPD",
        "Integral_Mode": "analytic_4c" if has_iodine else "df_jkfit",
        "DFT_CP_Int_kcal": cp_kcal,
        "DFT_Raw_Int_kcal": raw_kcal,
        "DFT_BSSE_kcal": cp_kcal - raw_kcal,
    }
    with open(cfg["json_out"], "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
"""

PYSCF_QTAIM_WORKER = r"""import json
import sys
import numpy as np
from pyscf import dft, gto, lib

BOHR_PER_ANG = 1.8897261246257702
Z_MAP = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "Cl": 17, "Br": 35, "I": 53}
# 28-electron [Ar]3d10 inner-core Electron Density Function (EDF) for def2-ECP Iodine (Z=53)
EDF_IODINE_28 = [(2.0, 900.0), (8.0, 95.0), (8.0, 18.0), (10.0, 6.5)]

cfg = json.loads(sys.argv[1])
lib.num_threads(int(cfg["threads"]))

atoms_ang = cfg["atoms"]
has_iodine = any(el == "I" for _, el, _, _, _ in atoms_ang)
iodine_pos_bohr = [
    np.array([x, y, z], dtype=np.float64) * BOHR_PER_ANG
    for _, el, x, y, z in atoms_ang if el == "I"
]

atom_str = "\n".join(f"{el} {x:.6f} {y:.6f} {z:.6f}" for _, el, x, y, z in atoms_ang)
mol = gto.M(
    atom=atom_str,
    unit="Angstrom",
    basis="def2-tzvpd",
    ecp="def2-tzvpd",
    max_memory=16000,
    verbose=0,
)

if has_iodine:
    mf = dft.RKS(mol)
else:
    mf = dft.RKS(mol).density_fit(auxbasis="def2-universal-jkfit")
mf.xc = "HYB_GGA_XC_WB97X_D"
mf.conv_tol = 1e-8
mf.kernel()

C_occ = mf.mo_coeff[:, mf.mo_occ > 0]

def eval_edf_core(pts_bohr):
    n_pts = len(pts_bohr)
    rho_c = np.zeros(n_pts, dtype=np.float64)
    grad_c = np.zeros((n_pts, 3), dtype=np.float64)
    hess_c = np.zeros((n_pts, 3, 3), dtype=np.float64)
    for r_i in iodine_pos_bohr:
        d = pts_bohr - r_i[None, :]
        r2 = np.sum(d * d, axis=1)
        for n_el, alpha in EDF_IODINE_28:
            mask = (alpha * r2) < 85.0
            if not np.any(mask):
                continue
            dm = d[mask]
            pref = n_el * ((alpha / np.pi) ** 1.5)
            f = pref * np.exp(-alpha * r2[mask])
            rho_c[mask] += f
            grad_c[mask] += (-2.0 * alpha * f)[:, None] * dm
            for a in range(3):
                for b in range(a, 3):
                    term = 4.0 * (alpha ** 2) * dm[:, a] * dm[:, b]
                    if a == b:
                        term = term - 2.0 * alpha
                    v_ab = term * f
                    hess_c[mask, a, b] += v_ab
                    if a != b:
                        hess_c[mask, b, a] += v_ab
    return rho_c, grad_c, hess_c

def eval_qtaim_batch(pts_bohr):
    ao = mol.eval_gto("GTOval_sph_deriv2", pts_bohr)
    mo = np.einsum("kpm,mi->kpi", ao, C_occ, optimize=True)
    phi = mo[0]
    dphi = mo[1:4]
    rho = 2.0 * np.sum(phi * phi, axis=1)
    grad_rho = 4.0 * np.einsum("pi,api->pa", phi, dphi, optimize=True)
    G_lagr = np.sum(dphi * dphi, axis=(0, 2))
    n_pts = phi.shape[0]
    hess_rho = np.zeros((n_pts, 3, 3), dtype=np.float64)
    idx_map = {
        (0, 0): 4, (0, 1): 5, (1, 0): 5, (0, 2): 6, (2, 0): 6,
        (1, 1): 7, (1, 2): 8, (2, 1): 8, (2, 2): 9,
    }
    for a in range(3):
        for b in range(a, 3):
            v = 4.0 * (np.sum(dphi[a] * dphi[b], axis=1) + np.sum(phi * mo[idx_map[(a, b)]], axis=1))
            hess_rho[:, a, b] = v
            if a != b:
                hess_rho[:, b, a] = v
    if iodine_pos_bohr:
        rc, gc, hc = eval_edf_core(pts_bohr)
        rho = rho + rc
        grad_rho = grad_rho + gc
        hess_rho = hess_rho + hc
    return rho, grad_rho, hess_rho, G_lagr

idx_x = cfg["idx_x"]
idx_o = cfg["idx_o"]
r_x_b = np.array(atoms_ang[idx_x][2:], dtype=np.float64) * BOHR_PER_ANG
r_o_b = np.array(atoms_ang[idx_o][2:], dtype=np.float64) * BOHR_PER_ANG

cand_starts = []
t_vals = np.linspace(0.25, 0.75, 101)
pts_1d = r_x_b[None, :] + t_vals[:, None] * (r_o_b - r_x_b)[None, :]
rho_1d, g_1d, _, _ = eval_qtaim_batch(pts_1d)
cand_starts.append(pts_1d[int(np.argmin(rho_1d))])
cand_starts.append(pts_1d[int(np.argmin(np.linalg.norm(g_1d, axis=1)))])

n_monA = cfg["n_monA"]
dists_to_o = [
    (i, np.linalg.norm(np.array(atoms_ang[i][2:]) * BOHR_PER_ANG - r_o_b))
    for i in range(n_monA)
]
closest_a = min(dists_to_o, key=lambda z: z[1])[0]
if closest_a != idx_x:
    r_ca = np.array(atoms_ang[closest_a][2:], dtype=np.float64) * BOHR_PER_ANG
    pts_ca = r_ca[None, :] + t_vals[:, None] * (r_o_b - r_ca)[None, :]
    rho_ca, g_ca, _, _ = eval_qtaim_batch(pts_ca)
    cand_starts.append(pts_ca[int(np.argmin(rho_ca))])
    cand_starts.append(pts_ca[int(np.argmin(np.linalg.norm(g_ca, axis=1)))])

atom_pos_bohr = [(lbl, np.array([x, y, z]) * BOHR_PER_ANG) for lbl, _, x, y, z in atoms_ang]
atom_dict_bohr = dict(atom_pos_bohr)

def trace_bond_path(r_bcp, v3_vec, step_b=0.04, max_st=400):
    results = []
    for sign in (-1.0, +1.0):
        r = r_bcp + sign * 0.04 * v3_vec
        pts = [r_bcp.copy(), r.copy()]
        hit = "None"
        for _ in range(max_st):
            nd = [(lbl, np.linalg.norm(r - p)) for lbl, p in atom_pos_bohr]
            best_lbl, best_d = min(nd, key=lambda z: z[1])
            if best_d < 0.35:
                pts.append(atom_dict_bohr[best_lbl])
                hit = best_lbl
                break
            _, g1, _, _ = eval_qtaim_batch(r[None, :])
            n1 = np.linalg.norm(g1[0])
            if n1 < 1e-9:
                break
            r_m = r + 0.5 * step_b * (g1[0] / n1)
            _, g2, _, _ = eval_qtaim_batch(r_m[None, :])
            n2 = np.linalg.norm(g2[0])
            if n2 < 1e-9:
                break
            r = r + step_b * (g2[0] / n2)
            pts.append(r.copy())
        arr = np.array(pts)
        bpl_a = float(np.sum(np.linalg.norm(np.diff(arr, axis=0), axis=1))) / BOHR_PER_ANG
        results.append((hit, bpl_a))
    return results[0][0], results[1][0], results[0][1] + results[1][1]

found_bcps = []
for r0 in cand_starts:
    r_cur = r0.copy()
    conv = False
    for _ in range(60):
        rv, gv, Hv, _ = eval_qtaim_batch(r_cur[None, :])
        g, H = gv[0], Hv[0]
        if np.linalg.norm(g) < 1e-10:
            conv = True
            break
        try:
            dr = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        if np.linalg.norm(dr) > 0.12:
            dr = dr * (0.12 / np.linalg.norm(dr))
        r_cur = r_cur + dr
        if np.linalg.norm(r_cur - r0) > 2.5:
            break
    if not conv:
        continue
    if any(np.linalg.norm(r_cur - prev["r_bohr"]) < 0.05 for prev in found_bcps):
        continue
    rv, gv, Hv, Gv = eval_qtaim_batch(r_cur[None, :])
    evals, evecs = np.linalg.eigh(Hv[0])
    order = np.argsort(evals)
    evals, evecs = evals[order], evecs[:, order]
    n_neg = int(np.sum(evals < -1e-6))
    n_pos = int(np.sum(evals > 1e-6))
    if not (n_neg == 2 and n_pos == 1):
        continue
    at1, at2, bpl_A = trace_bond_path(r_cur, evecs[:, 2])
    if not (("A_" in at1 and "HIS96_" in at2) or ("HIS96_" in at1 and "A_" in at2)):
        continue
    lap = float(np.sum(evals))
    G_au = float(Gv[0])
    V_au = 0.25 * lap - 2.0 * G_au
    H_au = G_au + V_au
    ellip = float(evals[0] / evals[1] - 1.0) if abs(evals[1]) > 1e-12 else 0.0
    found_bcps.append({
        "r_bohr": r_cur,
        "BCP_Type": "(3, -1)",
        "Path_Termini": f"{at1} -- {at2}",
        "d_Tip_BCP_A": round(float(np.linalg.norm(r_cur - r_x_b) / BOHR_PER_ANG), 4),
        "d_O_BCP_A": round(float(np.linalg.norm(r_cur - r_o_b) / BOHR_PER_ANG), 4),
        "Bond_Path_Len_A": round(bpl_A, 4),
        "rho_au": round(float(rv[0]), 6),
        "laplacian_rho_au": round(lap, 6),
        "G_au": round(G_au, 6),
        "V_au": round(V_au, 6),
        "H_au": round(H_au, 6),
        "AbsV_over_G": round(abs(V_au) / (G_au + 1e-18), 4),
        "Ellipticity": round(ellip, 4),
        "lambda1_au": round(float(evals[0]), 6),
        "lambda2_au": round(float(evals[1]), 6),
        "lambda3_au": round(float(evals[2]), 6),
    })

for item in found_bcps:
    item.pop("r_bohr", None)

if cfg.get("make_cubes", False):
    step_a = 0.11
    step_b = step_a * BOHR_PER_ANG
    x_a = np.arange(-2.5, 2.501, step_a)
    y_a = np.arange(-1.3, 3.701, step_a)
    z_a = np.arange(-1.3, 3.901, step_a)
    nx, ny, nz = len(x_a), len(y_a), len(z_a)
    gx, gy, gz = np.meshgrid(
        x_a * BOHR_PER_ANG, y_a * BOHR_PER_ANG, z_a * BOHR_PER_ANG, indexing="ij"
    )
    grid_pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

    rdg_all = np.empty(len(grid_pts), dtype=np.float64)
    sl2_all = np.empty(len(grid_pts), dtype=np.float64)
    c_rdg = 1.0 / (2.0 * (3.0 * np.pi ** 2) ** (1.0 / 3.0))

    chunk = 6000
    for s in range(0, len(grid_pts), chunk):
        rc, gc, Hc, _ = eval_qtaim_batch(grid_pts[s:s + chunk])
        ev_c = np.linalg.eigvalsh(Hc)
        l2_c = ev_c[:, 1]
        gn_c = np.linalg.norm(gc, axis=1)
        rdg_c = c_rdg * gn_c / np.maximum(rc, 1e-18) ** (4.0 / 3.0)
        rdg_all[s:s + chunk] = np.where(rc > 0.15, 100.0, np.minimum(rdg_c, 100.0))
        sl2_all[s:s + chunk] = np.where(l2_c >= 0.0, rc, -rc)

    def write_cube(fname, comment, data_flat):
        orig_b = [x_a[0] * BOHR_PER_ANG, y_a[0] * BOHR_PER_ANG, z_a[0] * BOHR_PER_ANG]
        with open(fname, "w", encoding="utf-8") as fc:
            fc.write(f"{comment}\nAnalytical wB97X-D/def2-TZVPD QTAIM/NCI grid\n")
            fc.write(f"{len(atoms_ang):5d} {orig_b[0]:12.6f} {orig_b[1]:12.6f} {orig_b[2]:12.6f}\n")
            fc.write(f"{nx:5d} {step_b:12.6f} {0.0:12.6f} {0.0:12.6f}\n")
            fc.write(f"{ny:5d} {0.0:12.6f} {step_b:12.6f} {0.0:12.6f}\n")
            fc.write(f"{nz:5d} {0.0:12.6f} {0.0:12.6f} {step_b:12.6f}\n")
            for _, el, ax, ay, az in atoms_ang:
                znum = Z_MAP[el]
                fc.write(
                    f"{znum:5d} {float(znum):12.6f} "
                    f"{ax * BOHR_PER_ANG:12.6f} {ay * BOHR_PER_ANG:12.6f} {az * BOHR_PER_ANG:12.6f}\n"
                )
            arr3 = data_flat.reshape((nx, ny, nz))
            for ix in range(nx):
                for iy in range(ny):
                    row_z = arr3[ix, iy, :]
                    for k in range(0, nz, 6):
                        fc.write("".join(f"{v:13.5E}" for v in row_z[k:k + 6]) + "\n")

    write_cube(cfg["rdg_cube"], f"NCI RDG {cfg['sub']}", rdg_all)
    write_cube(cfg["sl2_cube"], f"NCI sign(lambda2)*rho {cfg['sub']}", sl2_all)

with open(cfg["json_out"], "w", encoding="utf-8") as f:
    json.dump({"Substituent": cfg["sub"], "BCPs": found_bcps}, f, indent=2)
"""


def build_dimer_xyz(mon_coords, d_xo, theta1_deg, theta2_deg):
    t1, t2 = np.radians(theta1_deg), np.radians(theta2_deg)
    u_xo = np.array([0.0, np.sin(t1), -np.cos(t1)])
    r_o = d_xo * u_xo
    e1 = -u_xo
    e2 = np.array([0.0, np.cos(t1), np.sin(t1)])
    u_oc = np.cos(t2) * e1 + np.sin(t2) * e2
    u_oc /= np.linalg.norm(u_oc)
    ex_t = np.array([1.0, 0.0, 0.0])
    ey_t = np.cross(u_oc, ex_t)
    r_mat = np.column_stack([ex_t, ey_t, u_oc])
    mon_a = [(el, np.array([x, y, z], dtype=np.float64)) for el, x, y, z in mon_coords]
    mon_b = [(el, r_o + r_mat @ np.array([x, y, z], dtype=np.float64)) for el, x, y, z in NMA_CANON]
    return mon_a, mon_b


def rotate_methyl_hydrogens(coords, phi_deg):
    phi = np.radians(phi_deg)
    c_p, s_p = np.cos(phi), np.sin(phi)
    out = [list(row) for row in coords]
    for idx in (13, 14, 15):
        el, x, y, z = out[idx]
        out[idx] = [el, c_p * x - s_p * y, s_p * x + c_p * y, z]
    return out


def make_psi4_geom(mon_a, mon_b):
    lines = ["0 1"] + [f"  {el:<3s} {p[0]:10.5f} {p[1]:10.5f} {p[2]:10.5f}" for el, p in mon_a]
    lines += ["--", "0 1"] + [f"  {el:<3s} {p[0]:10.5f} {p[1]:10.5f} {p[2]:10.5f}" for el, p in mon_b]
    lines.append("units angstrom\nno_reorient\nno_com\nsymmetry c1")
    return "\n".join(lines)


def write_xyz(path, title, mon_a, mon_b):
    lines = [str(len(mon_a) + len(mon_b)), title] + [
        f"{el:<3s} {p[0]:10.5f} {p[1]:10.5f} {p[2]:10.5f}" for el, p in (mon_a + mon_b)
    ]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_worker(worker_file, cfg):
    if os.path.exists(cfg["json_out"]):
        with open(cfg["json_out"], encoding="utf-8") as f:
            return json.load(f)
    for tmp in SCRATCH_DIR.glob("*"):
        if tmp.is_file():
            tmp.unlink(missing_ok=True)
    cfg["threads"] = N_THREADS
    cfg["scratch_dir"] = str(SCRATCH_DIR)
    env = os.environ.copy()
    env["PSI_SCRATCH"] = str(SCRATCH_DIR)
    env["OMP_NUM_THREADS"] = str(N_THREADS)
    res = subprocess.run(
        [sys.executable, str(worker_file), json.dumps(cfg)],
        env=env, capture_output=True, text=True,
    )
    if res.returncode != 0:
        print("STDOUT:", res.stdout[-800:], flush=True)
        print("STDERR:", res.stderr[-1500:], flush=True)
        raise RuntimeError(f"Task failed: {cfg.get('json_out')}")
    with open(cfg["json_out"], encoding="utf-8") as f:
        return json.load(f)


def main():
    t0 = time.time()
    print(f"Working directory : {WORK_DIR}", flush=True)
    print(f"CPU threads       : {N_THREADS}", flush=True)

    psi4_w = WORK_DIR / "_psi4_worker.py"
    pyscf_w = WORK_DIR / "_pyscf_qtaim_worker.py"
    psi4_w.write_text(PSI4_WORKER, encoding="utf-8")
    pyscf_w.write_text(PYSCF_QTAIM_WORKER, encoding="utf-8")

    sapt_rows = []
    rotor_rows = []
    dft_rows = []
    qtaim_rows = []

    print("\n=== STEP 1/3: Canonical SAPT0 / def2-SVPD (Pocket vs IsoDist_180 vs Ideal_180_Opt) ===", flush=True)
    for sub, (d_md, th1_md, th2_md, sum_vdw) in DIMER_SPECS.items():
        tag = sub.replace("-", "")
        mon_a, mon_b = build_dimer_xyz(MONOMER_COORDS[sub], d_md, th1_md, th2_md)
        regime_lbl = "Ref_180_CT" if sub == "C6F5I_Ref" else "Pocket_MD"
        write_xyz(WORK_DIR / f"Dimer_{regime_lbl}_{tag}.xyz", f"{sub} {regime_lbl} d={d_md}", mon_a, mon_b)

        res_md = run_worker(psi4_w, {
            "task": "sapt0",
            "geom_str": make_psi4_geom(mon_a, mon_b),
            "out_log": str(WORK_DIR / f"sapt_{regime_lbl}_{tag}.log"),
            "json_out": str(WORK_DIR / f"sapt_{regime_lbl}_{tag}.json"),
        })
        row_md = {
            "Substituent": sub, "Regime": regime_lbl,
            "d_XO_A": d_md, "theta1_Deg": th1_md, "theta2_Deg": th2_md,
            **{k: round(v, 3) for k, v in res_md.items()},
        }
        sapt_rows.append(row_md)
        print(
            f"  [{regime_lbl:11s}] {sub:9s}: SAPT0 = {row_md['SAPT0_Total_kcal']:+6.2f} kcal/mol "
            f"(Elst={row_md['SAPT0_Elst_kcal']:+6.2f}, Exch={row_md['SAPT0_Exch_kcal']:+6.2f}, "
            f"Ind={row_md['SAPT0_Ind_kcal']:+6.2f}, Disp={row_md['SAPT0_Disp_kcal']:+6.2f})",
            flush=True,
        )

        if sub in ("4-F", "4-Cl", "4-Br", "4-I", "4-CN"):
            ma_iso, mb_iso = build_dimer_xyz(MONOMER_COORDS[sub], d_md, 180.0, 120.0)
            res_iso = run_worker(psi4_w, {
                "task": "sapt0",
                "geom_str": make_psi4_geom(ma_iso, mb_iso),
                "out_log": str(WORK_DIR / f"sapt_IsoDist180_{tag}.log"),
                "json_out": str(WORK_DIR / f"sapt_IsoDist180_{tag}.json"),
            })
            row_iso = {
                "Substituent": sub, "Regime": "IsoDist_180",
                "d_XO_A": d_md, "theta1_Deg": 180.0, "theta2_Deg": 120.0,
                **{k: round(v, 3) for k, v in res_iso.items()},
            }
            sapt_rows.append(row_iso)
            print(f"  [IsoDist_180] {sub:9s} (d={d_md:.3f} A, 180°): SAPT0 = {row_iso['SAPT0_Total_kcal']:+6.2f} kcal/mol", flush=True)

            best_opt = None
            for fac in (0.86, 0.89, 0.92, 0.95, 0.98):
                d_try = round(fac * sum_vdw, 3)
                ma_o, mb_o = build_dimer_xyz(MONOMER_COORDS[sub], d_try, 180.0, 120.0)
                r_o = run_worker(psi4_w, {
                    "task": "sapt0",
                    "geom_str": make_psi4_geom(ma_o, mb_o),
                    "out_log": str(WORK_DIR / f"sapt_IdealOpt_{tag}_{d_try}.log"),
                    "json_out": str(WORK_DIR / f"sapt_IdealOpt_{tag}_{d_try}.json"),
                })
                cand = {
                    "Substituent": sub, "Regime": "Ideal_180_Opt",
                    "d_XO_A": d_try, "theta1_Deg": 180.0, "theta2_Deg": 120.0,
                    **{k: round(v, 3) for k, v in r_o.items()},
                }
                if best_opt is None or cand["SAPT0_Total_kcal"] < best_opt["SAPT0_Total_kcal"]:
                    best_opt = cand
            sapt_rows.append(best_opt)
            write_xyz(
                WORK_DIR / f"Dimer_Ideal180Opt_{tag}.xyz",
                f"{sub} Ideal_180_Opt d={best_opt['d_XO_A']}",
                *build_dimer_xyz(MONOMER_COORDS[sub], best_opt["d_XO_A"], 180.0, 120.0),
            )
            print(f"  [Ideal180Opt] {sub:9s} (d_opt={best_opt['d_XO_A']:.3f} A): SAPT0 = {best_opt['SAPT0_Total_kcal']:+6.2f} kcal/mol", flush=True)

        if sub == "4-CH3":
            for phi in (0, 30, 60, 90):
                rot_c = rotate_methyl_hydrogens(MONOMER_COORDS["4-CH3"], phi)
                ma_r, mb_r = build_dimer_xyz(rot_c, d_md, th1_md, th2_md)
                r_rot = run_worker(psi4_w, {
                    "task": "sapt0",
                    "geom_str": make_psi4_geom(ma_r, mb_r),
                    "out_log": str(WORK_DIR / f"sapt_4CH3_phi{phi}.log"),
                    "json_out": str(WORK_DIR / f"sapt_4CH3_phi{phi}.json"),
                })
                rotor_rows.append({"phi_Deg": phi, **{k: round(v, 3) for k, v in r_rot.items()}})
            df_rot = pd.DataFrame(rotor_rows)
            e_arr = df_rot["SAPT0_Total_kcal"].values
            w_boltz = np.exp(-(e_arr - e_arr.min()) / (KB_KCAL * TEMP_K))
            w_boltz /= w_boltz.sum()
            df_rot["Boltzmann_Weight_300K"] = np.round(w_boltz, 4)
            df_rot.to_csv(WORK_DIR / "SAPT0_4CH3_Rotor300K.csv", index=False)
            boltz_mean = float(np.dot(w_boltz, e_arr))
            print(f"  [Rotor_300K ] 4-CH3 Boltzmann <SAPT0> = {boltz_mean:+6.2f} kcal/mol (range {e_arr.min():+.2f}..{e_arr.max():+.2f})", flush=True)

    pd.DataFrame(sapt_rows).to_csv(WORK_DIR / "SAPT0_Energy_Decomposition.csv", index=False)

    print("\n=== STEP 2/3: Supramolecular wB97X-D / def2-TZVPD (Counterpoise BSSE) ===", flush=True)
    for sub, (d_md, th1_md, th2_md, _) in DIMER_SPECS.items():
        t_s = time.time()
        tag = sub.replace("-", "")
        mon_a, mon_b = build_dimer_xyz(MONOMER_COORDS[sub], d_md, th1_md, th2_md)
        res_dft = run_worker(psi4_w, {
            "task": "dft_cp",
            "geom_str": make_psi4_geom(mon_a, mon_b),
            "out_log": str(WORK_DIR / f"dft_cp_{tag}.log"),
            "json_out": str(WORK_DIR / f"dft_cp_{tag}.json"),
        })
        dft_rows.append({
            "Substituent": sub,
            "Integral_Mode": res_dft["Integral_Mode"],
            "DFT_CP_Int_kcal": round(res_dft["DFT_CP_Int_kcal"], 3),
            "DFT_Raw_Int_kcal": round(res_dft["DFT_Raw_Int_kcal"], 3),
            "DFT_BSSE_kcal": round(res_dft["DFT_BSSE_kcal"], 3),
        })
        print(
            f"  [DFT-CP] {sub:9s} ({res_dft['Integral_Mode']:11s}, {time.time() - t_s:4.0f}s): "
            f"dE_CP = {res_dft['DFT_CP_Int_kcal']:+6.2f} kcal/mol (BSSE = {res_dft['DFT_BSSE_kcal']:+5.2f})",
            flush=True,
        )

    pd.DataFrame(dft_rows).to_csv(WORK_DIR / "DFT_Counterpoise_Summary.csv", index=False)

    print("\n=== STEP 3/3: Analytical QTAIM Bader Topology (with 28e EDF Core on I) & 3D NCI ===", flush=True)
    for sub, (d_md, th1_md, th2_md, _) in DIMER_SPECS.items():
        t_q = time.time()
        tag = sub.replace("-", "")
        mon_a, mon_b = build_dimer_xyz(MONOMER_COORDS[sub], d_md, th1_md, th2_md)
        idx_tip = int(np.argmin([x * x + y * y + z * z for _, x, y, z in MONOMER_COORDS[sub]]))
        atoms_list = [
            [f"A_{el}{i + 1}", el, float(p[0]), float(p[1]), float(p[2])]
            for i, (el, p) in enumerate(mon_a)
        ] + [
            ["HIS96_O" if j == 2 else f"HIS96_{el}{j + 1}", el, float(p[0]), float(p[1]), float(p[2])]
            for j, (el, p) in enumerate(mon_b)
        ]

        res_qt = run_worker(pyscf_w, {
            "sub": sub,
            "atoms": atoms_list,
            "n_monA": len(mon_a),
            "idx_x": idx_tip,
            "idx_o": len(mon_a) + 2,
            "make_cubes": True,
            "rdg_cube": str(WORK_DIR / f"NCI_{tag}_RDG.cube"),
            "sl2_cube": str(WORK_DIR / f"NCI_{tag}_signL2rho.cube"),
            "json_out": str(WORK_DIR / f"QTAIM_{tag}.json"),
        })
        if res_qt["BCPs"]:
            for bcp in res_qt["BCPs"]:
                qtaim_rows.append({"Substituent": sub, **bcp})
                print(
                    f"  [QTAIM ] {sub:9s} ({time.time() - t_q:3.0f}s): {bcp['Path_Termini']:18s} | "
                    f"rho={bcp['rho_au']:.5f}, lap={bcp['laplacian_rho_au']:+.5f}, "
                    f"H(r)={bcp['H_au']:+.6f}, |V|/G={bcp['AbsV_over_G']:.3f}",
                    flush=True,
                )
        else:
            qtaim_rows.append({"Substituent": sub, "BCP_Type": "None", "Path_Termini": "No Intermolecular BCP"})
            print(f"  [QTAIM ] {sub:9s} ({time.time() - t_q:3.0f}s): No intermolecular (3,-1) BCP", flush=True)

    pd.DataFrame(qtaim_rows).to_csv(WORK_DIR / "QTAIM_Bader_BCP_Summary.csv", index=False)
    shutil.rmtree(SCRATCH_DIR, ignore_errors=True)

    zip_out = BASE_DIR / "Linux_QM_Module1_Results.zip"
    with zipfile.ZipFile(zip_out, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(WORK_DIR.iterdir()):
            if p.suffix in (".csv", ".json", ".xyz") and not p.name.startswith("_"):
                zf.write(p, arcname=p.name)

    print(f"\n=== MODULE 1 COMPLETED IN {(time.time() - t0) / 60.0:.1f} MIN ===", flush=True)
    print(f"Summary archive ready for upload: {zip_out}", flush=True)


if __name__ == "__main__":
    main()
