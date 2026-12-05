#!/usr/bin/env python3
"""
Block 1: Monomer Standardization (wB97X-D/def2-TZVPD) and Dimer Library Assembly.
- NMA optimized via Psi4 (DF-RKS, RAM scratch /dev/shm).
- C6F5I_Ref (I, ECP-28) optimized via PySCF (DF-RKS + geomeTRIC) to avoid Psi4 1.11 def2-TZVPD I-ECP bug.
- Assembles all 93 dimer .xyz geometries from MD medians (md_pocket_geometries.csv) and 4HG7 (1.pdb).
"""
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psi4
from pyscf import dft, gto, lib
from pyscf.geomopt.geometric_solver import optimize as pyscf_optimize

BOHR_TO_ANG = 0.529177210903
BASE_DIR = Path(__file__).resolve().parent
STRUCT_DIR = BASE_DIR / "structures"
MONO_DIR = STRUCT_DIR / "monomers"
DIMER_DIR = STRUCT_DIR / "dimers"
RAM_SCRATCH = Path("/dev/shm/psi4_nutlin_block1")

for d in (MONO_DIR, DIMER_DIR, RAM_SCRATCH):
    d.mkdir(parents=True, exist_ok=True)

N_THREADS = min(8, os.cpu_count() or 4)
lib.num_threads(N_THREADS)
os.environ["PSI_SCRATCH"] = str(RAM_SCRATCH)
psi4.core.IOManager.shared_object().set_default_path(str(RAM_SCRATCH))
psi4.set_num_threads(N_THREADS)
psi4.set_memory("8 GB")

# Jaguar-optimized (wB97X-D/def2-TZVPD) 4-X-toluenes: tip at (0,0,0), C_para->tip along +Z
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
}

NMA_INIT = [
    ["C", -1.2756, -0.0174, 2.0253], ["C", 0.0000, 0.0000, 1.2264], ["O", 0.0000, 0.0000, 0.0000],
    ["N", 1.1433, 0.0000, 1.9930], ["C", 2.4445, -0.0802, 1.3788], ["H", -1.0993, 0.2469, 3.0717],
    ["H", -1.9725, 0.7116, 1.6023], ["H", -1.7138, -1.0176, 1.9783], ["H", 1.0671, -0.2089, 2.9796],
    ["H", 3.1927, 0.2425, 2.1064], ["H", 2.4869, 0.5575, 0.4917], ["H", 2.6316, -1.1180, 1.0907],
]

C6F5I_INIT = [
    ["F", 0.0000, 0.0, -6.2738], ["C", 0.0000, 0.0, -4.9175], ["C", 1.2117, 0.0, -4.2179],
    ["F", 2.3859, 0.0, -4.8968], ["C", 1.2130, 0.0, -2.8183], ["F", 2.3923, 0.0, -2.1477],
    ["C", 0.0000, 0.0, -2.1152], ["I", 0.0000, 0.0, 0.0000], ["C", -1.2130, 0.0, -2.8183],
    ["F", -2.3923, 0.0, -2.1477], ["C", -1.2117, 0.0, -4.2179], ["F", -2.3859, 0.0, -4.8968],
]

RING7_IDXS = {
    "4-F": [0, 1, 2, 3, 4, 6, 7], "4-Cl": [0, 1, 2, 3, 4, 6, 7],
    "4-Br": [0, 1, 2, 3, 4, 6, 7], "4-I": [0, 1, 2, 3, 4, 6, 7],
    "4-CH3": [0, 1, 2, 3, 4, 6, 7], "4-CN": [0, 1, 2, 3, 4, 7, 8],
    "4-CF3": [0, 1, 2, 3, 4, 9, 10],
}

def clean_ram_scratch():
    for p in RAM_SCRATCH.glob("*"):
        if p.is_file():
            p.unlink(missing_ok=True)

def write_xyz(path, comment, atoms):
    lines = [str(len(atoms)), comment] + [
        f"{el:<3s} {x:12.6f} {y:12.6f} {z:12.6f}" for el, x, y, z in atoms
    ]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")

def align_canonical_frame(atoms, idx_origin, idx_axis_z, idx_pos_x, z_sign=1.0):
    pts = np.array([[x, y, z] for _, x, y, z in atoms], dtype=np.float64)
    pts = pts - pts[idx_origin]
    ez = z_sign * pts[idx_axis_z] / np.linalg.norm(pts[idx_axis_z])
    vx = pts[idx_pos_x] - np.dot(pts[idx_pos_x], ez) * ez
    ex = vx / np.linalg.norm(vx)
    ey = np.cross(ez, ex)
    rot = np.column_stack([ex, ey, ez])
    pts_c = pts @ rot
    return [[atoms[i][0], float(pts_c[i, 0]), float(pts_c[i, 1]), float(pts_c[i, 2])] for i in range(len(atoms))]

def opt_nma_psi4():
    cache_json = MONO_DIR / "NMA_opt.json"
    if cache_json.exists():
        data = json.loads(cache_json.read_text(encoding="utf-8"))
        print(f"  [CACHED] NMA       : E = {data['energy_ha']:.6f} Ha", flush=True)
        return data["atoms"]

    print("  [START ] Optimizing NMA (Psi4 wB97X-D/def2-TZVPD, DF-JKFIT)...", flush=True)
    t0 = time.time()
    clean_ram_scratch()
    psi4.core.set_output_file(str(MONO_DIR / "NMA_opt.log"), False)
    geom_s = "0 1\n" + "\n".join(f"{el} {x:.6f} {y:.6f} {z:.6f}" for el, x, y, z in NMA_INIT)
    geom_s += "\nunits angstrom\nsymmetry c1"
    mol = psi4.geometry(geom_s)
    psi4.set_options({
        "basis": "def2-tzvpd",
        "df_basis_scf": "def2-universal-jkfit",
        "scf_type": "df",
        "e_convergence": 1e-7,
        "d_convergence": 1e-7,
        "g_convergence": "gau",
    })
    e_ha = float(psi4.optimize("wb97x-d", molecule=mol))
    xyz_ang = np.asarray(mol.geometry()) * BOHR_TO_ANG
    psi4.core.clean()
    psi4.core.clean_options()
    clean_ram_scratch()

    raw_opt = [[NMA_INIT[i][0], float(xyz_ang[i, 0]), float(xyz_ang[i, 1]), float(xyz_ang[i, 2])] for i in range(len(NMA_INIT))]
    aligned = align_canonical_frame(raw_opt, idx_origin=2, idx_axis_z=1, idx_pos_x=3, z_sign=1.0)
    write_xyz(MONO_DIR / "NMA_opt.xyz", f"NMA wB97X-D/def2-TZVPD E={e_ha:.6f}", aligned)
    cache_json.write_text(json.dumps({"energy_ha": e_ha, "atoms": aligned}, indent=2), encoding="utf-8")
    print(f"  [OPT OK] NMA       : E = {e_ha:.6f} Ha ({time.time() - t0:.1f} s)", flush=True)
    return aligned

def opt_c6f5i_pyscf():
    cache_json = MONO_DIR / "C6F5I_Ref_opt.json"
    if cache_json.exists():
        data = json.loads(cache_json.read_text(encoding="utf-8"))
        print(f"  [CACHED] C6F5I_Ref : E = {data['energy_ha']:.6f} Ha", flush=True)
        return data["atoms"]

    print("  [START ] Optimizing C6F5I_Ref (PySCF wB97X-D/def2-TZVPD, DF-JKFIT + geomeTRIC)...", flush=True)
    t0 = time.time()
    atom_str = "\n".join(f"{el} {x:.6f} {y:.6f} {z:.6f}" for el, x, y, z in C6F5I_INIT)
    mol = gto.M(atom=atom_str, unit="Angstrom", basis="def2-tzvpd", ecp="def2-tzvpd", max_memory=8000, verbose=0)
    mf = dft.RKS(mol).density_fit(auxbasis="def2-universal-jkfit")
    mf.xc = "HYB_GGA_XC_WB97X_D"
    mf.conv_tol = 1e-8

    step_counter = {"n": 0}
    def live_cb(envs):
        step_counter["n"] += 1
        try:
            e_now = float(envs["energy"])
            g_max = float(np.max(np.abs(envs["gradients"])))
            print(f"           -> C6F5I step {step_counter['n']:02d}: E = {e_now:.6f} Ha | max|grad| = {g_max:.2e} ({time.time()-t0:.0f}s)", flush=True)
        except Exception:
            print(f"           -> C6F5I step {step_counter['n']:02d} done ({time.time()-t0:.0f}s)", flush=True)

    mol_opt = pyscf_optimize(mf, maxsteps=25, callback=live_cb)
    mf_final = dft.RKS(mol_opt).density_fit(auxbasis="def2-universal-jkfit")
    mf_final.xc = "HYB_GGA_XC_WB97X_D"
    mf_final.conv_tol = 1e-8
    e_ha = float(mf_final.kernel())

    coords_ang = mol_opt.atom_coords(unit="Angstrom")
    raw_opt = [[mol_opt.atom_symbol(i), float(coords_ang[i, 0]), float(coords_ang[i, 1]), float(coords_ang[i, 2])] for i in range(mol_opt.natm)]
    aligned = align_canonical_frame(raw_opt, idx_origin=7, idx_axis_z=6, idx_pos_x=4, z_sign=-1.0)
    d_ci = float(np.linalg.norm(np.array(aligned[6][1:]) - np.array(aligned[7][1:])))
    write_xyz(MONO_DIR / "C6F5I_Ref_opt.xyz", f"C6F5I_Ref PySCF wB97X-D/def2-TZVPD E={e_ha:.6f} d(C-I)={d_ci:.4f}", aligned)
    cache_json.write_text(json.dumps({"energy_ha": e_ha, "d_CI_A": round(d_ci, 4), "atoms": aligned}, indent=2), encoding="utf-8")
    print(f"  [OPT OK] C6F5I_Ref : E = {e_ha:.6f} Ha | d(C-I) = {d_ci:.4f} A ({time.time() - t0:.1f} s)", flush=True)
    return aligned

def rotate_para_rotor(mrows, rotor_idxs, phi_deg):
    phi = np.radians(phi_deg)
    cp, sp = np.cos(phi), np.sin(phi)
    out = [list(r) for r in mrows]
    for idx in rotor_idxs:
        el, x, y, z = out[idx]
        out[idx] = [el, float(cp * x - sp * y), float(sp * x + cp * y), float(z)]
    return out

def build_nma_dimer(mon_a_coords, nma_coords, d_xo, theta1_deg, theta2_deg):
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
    mon_a = [[el, float(x), float(y), float(z)] for el, x, y, z in mon_a_coords]
    mon_b = []
    for el, x, y, z in nma_coords:
        p = r_o + r_mat @ np.array([x, y, z])
        mon_b.append([el, float(p[0]), float(p[1]), float(p[2])])
    return mon_a, mon_b

def load_4hg7_his96_and_nut():
    pdb_candidates = [
        BASE_DIR / "1.pdb",
        Path.home() / "Downloads" / "1.pdb",
        Path("/home/daniil/Documents/Research/NUTLIN MD HALO/1.pdb"),
    ]
    pdb_path = next((p for p in pdb_candidates if p.exists()), None)
    if pdb_path is None:
        raise FileNotFoundError("Place 1.pdb into ~/nutlin_mdm2_qm_repo/1.pdb and rerun.")

    pdb = {}
    for line in pdb_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(("ATOM  ", "HETATM")) and line[16].strip() in ("", "A"):
            resi = int(line[22:26].strip())
            aname = line[12:16].strip()
            elem = line[76:78].strip()
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            pdb[(resi, aname)] = (elem, xyz)

    def cap_methyl(c_pos, h1_pos, r1_pos, r2_pos, ch=1.090):
        return [
            c_pos + ch * (h1_pos - c_pos) / np.linalg.norm(h1_pos - c_pos),
            c_pos + ch * (r1_pos - c_pos) / np.linalg.norm(r1_pos - c_pos),
            c_pos + ch * (r2_pos - c_pos) / np.linalg.norm(r2_pos - c_pos),
        ]

    ace_h = cap_methyl(pdb[(95, "CA")][1], pdb[(95, "HA")][1], pdb[(95, "N")][1], pdb[(95, "CB")][1])
    nme_h = cap_methyl(pdb[(97, "CA")][1], pdb[(97, "HA")][1], pdb[(97, "C")][1], pdb[(97, "CB")][1])

    his_order = ["N", "H", "CA", "HA", "CB", "HB2", "HB3", "CG", "ND1", "CD2", "HD2", "CE1", "HE1", "NE2", "HE2", "C", "O"]
    raw_b = [
        ("ACE_CMe", "C", pdb[(95, "CA")][1]), ("ACE_C", "C", pdb[(95, "C")][1]), ("ACE_O", "O", pdb[(95, "O")][1]),
        ("ACE_H1", "H", ace_h[0]), ("ACE_H2", "H", ace_h[1]), ("ACE_H3", "H", ace_h[2]),
    ] + [(f"HIS96_{a}", *pdb[(96, a)]) for a in his_order] + [
        ("NME_N", "N", pdb[(97, "N")][1]), ("NME_H", "H", pdb[(97, "H")][1]), ("NME_CMe", "C", pdb[(97, "CA")][1]),
        ("NME_H1", "H", nme_h[0]), ("NME_H2", "H", nme_h[1]), ("NME_H3", "H", nme_h[2]),
    ]
    mon_b = [[el, float(p[0]), float(p[1]), float(p[2])] for _, el, p in raw_b]
    b_labels = [lbl for lbl, _, _ in raw_b]
    idx_o_his96 = b_labels.index("HIS96_O")

    q1 = np.array([pdb[(201, a)][1] for a in ("C11", "C12", "C13", "C14", "C15", "C16", "C17")])
    q2 = np.array([pdb[(201, a)][1] for a in ("C11", "C12", "C17", "C16", "C15", "C14", "C13")])
    return mon_b, b_labels, idx_o_his96, q1, q2

def kabsch_align_to_nut(mrows, r7_idx, q_ref):
    pts = np.array([[r[1], r[2], r[3]] for r in mrows])
    p_sub = pts[r7_idx]
    cp, cq = p_sub.mean(axis=0), q_ref.mean(axis=0)
    u, _, vt = np.linalg.svd((p_sub - cp).T @ (q_ref - cq))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    aln = (pts - cp) @ rot.T + cq
    rmsd = float(np.sqrt(np.mean(np.sum((aln[r7_idx] - q_ref) ** 2, axis=1))))
    return [[mrows[i][0], float(aln[i, 0]), float(aln[i, 1]), float(aln[i, 2])] for i in range(len(mrows))], rmsd

def min_inter_dist(mon_a, mon_b):
    pa = np.array([[x, y, z] for _, x, y, z in mon_a])
    pb = np.array([[x, y, z] for _, x, y, z in mon_b])
    return float(np.linalg.norm(pa[:, None, :] - pb[None, :, :], axis=-1).min())

def main():
    t_all = time.time()
    print("=== BLOCK 1: Monomer Standardization & 93-Dimer Library Assembly ===", flush=True)
    nma_opt = opt_nma_psi4()
    c6f5i_opt = opt_c6f5i_pyscf()

    for sub, coords in MONOMER_COORDS.items():
        write_xyz(MONO_DIR / f"{sub.replace('-', '')}_Jaguar_opt.xyz", f"{sub} Jaguar wB97X-D/def2-TZVPD", coords)

    df_md = pd.read_csv(BASE_DIR / "md_pocket_geometries.csv").set_index("Substituent")
    his96_b, his96_labels, idx_o_his, q1, q2 = load_4hg7_his96_and_nut()
    write_xyz(MONO_DIR / "Ac_His96_HIE_NHMe_4HG7.xyz", "Ac-His96(HIE)-NHMe from 4HG7 (1.pdb)", his96_b)

    manifest = []

    def register_dimer(dimer_id, series, sub, regime, mon_a, mon_b, d_ref, th1, th2, idx_tip, idx_acc_o, extra=None):
        xyz_name = f"{dimer_id}.xyz"
        write_xyz(DIMER_DIR / xyz_name, f"{dimer_id} | {sub} | {regime} | d={d_ref:.3f} th1={th1:.1f}", mon_a + mon_b)
        rec = {
            "dimer_id": dimer_id,
            "xyz_file": f"structures/dimers/{xyz_name}",
            "series": series,
            "substituent": sub,
            "regime": regime,
            "n_monA": len(mon_a),
            "n_monB": len(mon_b),
            "idx_tip_A": int(idx_tip),
            "idx_o_B": int(len(mon_a) + idx_acc_o),
            "d_axis_A": round(float(d_ref), 3),
            "theta1_deg": round(float(th1), 1),
            "theta2_deg": round(float(th2), 1),
            "min_inter_A": round(min_inter_dist(mon_a, mon_b), 3),
        }
        if extra:
            rec.update(extra)
        manifest.append(rec)

    # Series A: NMA (His96:C=O) across 3 core regimes + 8-point linear 180 deg scan
    for sub in ("4-F", "4-Cl", "4-Br", "4-I", "4-CH3", "4-CN", "4-CF3"):
        row = df_md.loc[sub]
        tag = sub.replace("-", "")
        d_md = float(row["Basin_d_Med_A"])
        th1_md = float(row["Basin_theta1_Med_Deg"])
        th2_md = float(row["Basin_theta2_Med_Deg"])
        svdw = float(row["Sum_vdW_A"])
        idx_tip = 6 if sub == "4-CN" else 5

        base_m = rotate_para_rotor(MONOMER_COORDS[sub], [6, 7, 8], 262.0) if sub == "4-CF3" else MONOMER_COORDS[sub]

        ma, mb = build_nma_dimer(base_m, nma_opt, d_md, th1_md, th2_md)
        register_dimer(f"NMA_{tag}_Pocket_MD", "NMA_Main", sub, "Pocket_MD", ma, mb, d_md, th1_md, th2_md, idx_tip, 2)

        ma_iso, mb_iso = build_nma_dimer(base_m, nma_opt, d_md, 180.0, 120.0)
        register_dimer(f"NMA_{tag}_IsoDist_180", "NMA_Main", sub, "IsoDist_180", ma_iso, mb_iso, d_md, 180.0, 120.0, idx_tip, 2)

        d_n92 = round(0.92 * svdw, 3)
        ma_n92, mb_n92 = build_nma_dimer(base_m, nma_opt, d_n92, 180.0, 120.0)
        register_dimer(f"NMA_{tag}_NormVdW092_180", "NMA_Main", sub, "NormVdW_092_180", ma_n92, mb_n92, d_n92, 180.0, 120.0, idx_tip, 2)

        for fac in (0.86, 0.89, 0.92, 0.95, 0.98, 1.04, 1.10, 1.18):
            d_s = round(fac * svdw, 3)
            ma_s, mb_s = build_nma_dimer(base_m, nma_opt, d_s, 180.0, 120.0)
            register_dimer(
                f"NMA_{tag}_Scan180_{int(round(fac*100)):03d}",
                "NMA_Scan180", sub, "Scan_180", ma_s, mb_s, d_s, 180.0, 120.0, idx_tip, 2,
                extra={"vdw_factor": fac},
            )

    # Series B: Positive incipient-covalency control C6F5I ... O=C(NMA)
    ma_ref, mb_ref = build_nma_dimer(c6f5i_opt, nma_opt, 2.800, 180.0, 120.0)
    register_dimer("NMA_C6F5I_Ref_180", "NMA_Main", "C6F5I_Ref", "Ref_180_CT", ma_ref, mb_ref, 2.800, 180.0, 120.0, 7, 2)

    # Series C: 4-CH3 Methyl Rotor (300 K Boltzmann scan)
    r_ch3 = df_md.loc["4-CH3"]
    for phi in (0, 30, 60, 90):
        rot_c = rotate_para_rotor(MONOMER_COORDS["4-CH3"], [13, 14, 15], phi)
        ma_r, mb_r = build_nma_dimer(rot_c, nma_opt, float(r_ch3["Basin_d_Med_A"]), float(r_ch3["Basin_theta1_Med_Deg"]), float(r_ch3["Basin_theta2_Med_Deg"]))
        register_dimer(f"Rotor_4CH3_phi{phi:02d}", "Rotor_4CH3", "4-CH3", f"Rotor_phi{phi}", ma_r, mb_r, float(r_ch3["Basin_d_Med_A"]), float(r_ch3["Basin_theta1_Med_Deg"]), float(r_ch3["Basin_theta2_Med_Deg"]), 5, 2, extra={"phi_deg": phi})

    # Series D: Trp23 Subpocket Asymmetry Control (Leu54:O orthogonal geometry from MD)
    for sub in ("4-Cl", "4-Br", "4-I"):
        row = df_md.loc[sub]
        tag = sub.replace("-", "")
        d_l54 = float(row["Trp23_Leu54_d_Med_A"])
        t1_l54 = float(row["Trp23_Leu54_theta1_Med_Deg"])
        ma_l, mb_l = build_nma_dimer(MONOMER_COORDS[sub], nma_opt, d_l54, t1_l54, 120.0)
        register_dimer(f"Trp23_Leu54_{tag}_MD", "Trp23_Leu54", sub, "Trp23_MD", ma_l, mb_l, d_l54, t1_l54, 120.0, 5, 2)

    # Series E: Full Capped Residue Ac-His96(HIE)-NHMe from 4HG7 (1.pdb)
    for sub in ("4-F", "4-Cl", "4-Br", "4-I", "4-CH3", "4-CN", "4-CF3"):
        tag = sub.replace("-", "")
        idx_tip = 6 if sub == "4-CN" else 5
        m_src = MONOMER_COORDS[sub]
        if sub == "4-CH3":
            m_src = rotate_para_rotor(m_src, [13, 14, 15], 10.0)
        elif sub == "4-CF3":
            m_src = rotate_para_rotor(m_src, [6, 7, 8], 35.0)

        aln1, rmsd1 = kabsch_align_to_nut(m_src, RING7_IDXS[sub], q1)
        aln2, rmsd2 = kabsch_align_to_nut(m_src, RING7_IDXS[sub], q2)
        best_a, best_rmsd = (aln1, rmsd1) if min_inter_dist(aln1, his96_b) >= min_inter_dist(aln2, his96_b) else (aln2, rmsd2)

        p_tip = np.array(best_a[idx_tip][1:])
        p_o = np.array(his96_b[idx_o_his][1:])
        d_xo_xray = float(np.linalg.norm(p_tip - p_o))
        register_dimer(
            f"FullHis96_{tag}_4HG7", "Full_His96", sub, "FullHis96_4HG7",
            best_a, his96_b, d_xo_xray, 0.0, 0.0, idx_tip, idx_o_his,
            extra={"kabsch_rmsd_A": round(best_rmsd, 4), "his96_labels": his96_labels},
        )

    shutil.rmtree(RAM_SCRATCH, ignore_errors=True)
    manifest_json = BASE_DIR / "dimer_manifest.json"
    manifest_csv = BASE_DIR / "dimer_manifest_summary.csv"
    manifest_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    df_man = pd.DataFrame([{k: v for k, v in r.items() if k != "his96_labels"} for r in manifest])
    df_man.to_csv(manifest_csv, index=False)

    print(f"\n=== BLOCK 1 COMPLETE IN {time.time() - t_all:.1f} s ({len(manifest)} DIMERS) ===", flush=True)
    print(df_man[df_man["series"] != "NMA_Scan180"][
        ["dimer_id", "series", "substituent", "regime", "d_axis_A", "theta1_deg", "min_inter_A"]
    ].to_string(index=False))

if __name__ == "__main__":
    main()
