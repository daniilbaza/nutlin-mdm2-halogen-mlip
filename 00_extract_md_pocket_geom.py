#!/usr/bin/env python3
"""
Step 0: Read-only extraction of equilibrium (15-50 ns) His96:O, His96-ring,
and Leu54:O contact geometries across all 7 substituents (21 MD trajectories).
"""
import glob
import json
import os
import numpy as np
import pandas as pd
from schrodinger.application.desmond.packages import topo, traj

ROOT = "/home/daniil/Documents/Research/NUTLIN MD HALO"
OUT_DIR = os.path.expanduser("~/nutlin_mdm2_qm_repo")
R_VDW_O = 1.52

# (Substituent, Folder, Job_Prefix, Tip_vdW_Radius_A)
TARGETS = [
    ("4-F",   "F",   "F_4HG7_50ns_rep",            1.47),
    ("4-Cl",  "Cl",  "NEW_4HG7_Nutlin3a_50ns_rep", 1.75),
    ("4-Br",  "Br",  "4HG7_Nutlin2_Br_50ns_rep",   1.85),
    ("4-I",   "I",   "I_4HG7_50ns_rep",            1.98),
    ("4-CH3", "CH3", "CH3_Nutlin_50ns_rep",        1.70),
    ("4-CN",  "CN",  "CN_4HG7_50ns_rep",           1.55),
    ("4-CF3", "CF3", "4HG7_Nutlin_CF3_50ns_rep",   1.70),
]

def angle_deg(p1, p2, p3):
    v1 = p1 - p2
    v2 = p3 - p2
    cos_a = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12)
    return float(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0))))

def neighbors(cms_m, aid):
    a = cms_m.atom[aid]
    return [b.atom2 if b.atom1.index == aid else b.atom1 for b in a.bond]

def resolve_pocket_tip(cms_m, sub, base_aid):
    nbs = neighbors(cms_m, base_aid)
    c_para = [a.index for a in nbs if a.atomic_number == 6][0]
    if sub == "4-CN":
        n_tip = [a.index for a in nbs if a.atomic_number == 7][0]
        return n_tip, c_para, []
    if sub == "4-CF3":
        f_aids = [a.index for a in nbs if a.atomic_number == 9]
        return base_aid, c_para, f_aids
    return base_aid, c_para, []

def find_cms_direct(folder, bname):
    direct = os.path.join(ROOT, folder, bname, f"{bname}-out.cms")
    if os.path.isfile(direct):
        return direct
    hits = [
        p for p in glob.glob(os.path.join(ROOT, folder, "*", f"{bname}-out.cms"))
        if "DATA" not in p and "mmgbsa" not in p
    ]
    return hits[0] if hits else None

rows = []
json_payload = {}
medoid_cl_candidates = []

for sub, folder, prefix, r_tip in TARGETS:
    vdw_sum = round(r_tip + R_VDW_O, 2)
    d_his_all, th1_his_all, th2_his_all = [], [], []
    d_fmin_all, d_pipi_all = [], []
    d_leu_all, th1_leu_all = [], []

    for rep_i in (1, 2, 3):
        bname = f"{prefix}{rep_i}"
        cms_path = find_cms_direct(folder, bname)
        if not cms_path:
            raise FileNotFoundError(f"Missing CMS for {bname}")
        trj_path = os.path.join(os.path.dirname(cms_path), f"{bname}_trj")
        _, cms_m = topo.read_cms(cms_path)
        tr = traj.read_traj(trj_path)

        to_gid = lambda aid: topo.aids2gids(cms_m, [aid], include_pseudoatoms=False)[0]

        tip_leu, cpara_leu, f_leu = resolve_pocket_tip(cms_m, sub, 1555)
        tip_trp, cpara_trp, _ = resolve_pocket_tip(cms_m, sub, 1546)

        g_tip_l, g_cp_l = to_gid(tip_leu), to_gid(cpara_leu)
        g_tip_t, g_cp_t = to_gid(tip_trp), to_gid(cpara_trp)
        g_fl = [to_gid(fa) for fa in f_leu]

        aid_ho = [a.index for a in cms_m.atom if a.resnum == 96 and a.pdbname.strip() == "O"][0]
        aid_hc = [a.index for a in cms_m.atom if a.resnum == 96 and a.pdbname.strip() == "C"][0]
        aid_lo = [a.index for a in cms_m.atom if a.resnum == 54 and a.pdbname.strip() == "O"][0]
        g_ho, g_hc, g_lo = to_gid(aid_ho), to_gid(aid_hc), to_gid(aid_lo)

        g_ph6 = [to_gid(i) for i in (1551, 1552, 1553, 1554, 1556, 1557)]
        aid_im5 = [
            a.index for a in cms_m.atom
            if a.resnum == 96 and a.pdbname.strip() in ("CG", "ND1", "CD2", "CE1", "NE2")
        ]
        g_im5 = [to_gid(i) for i in aid_im5]

        for f_idx, fr in enumerate(tr[300:], start=300):
            pos = fr.pos()
            dh = float(np.linalg.norm(pos[g_tip_l] - pos[g_ho]))
            t1h = angle_deg(pos[g_cp_l], pos[g_tip_l], pos[g_ho])
            t2h = angle_deg(pos[g_tip_l], pos[g_ho], pos[g_hc])
            dpipi = float(np.linalg.norm(pos[g_ph6].mean(axis=0) - pos[g_im5].mean(axis=0)))

            dl = float(np.linalg.norm(pos[g_tip_t] - pos[g_lo]))
            t1l = angle_deg(pos[g_cp_t], pos[g_tip_t], pos[g_lo])

            d_his_all.append(dh)
            th1_his_all.append(t1h)
            th2_his_all.append(t2h)
            d_pipi_all.append(dpipi)
            d_leu_all.append(dl)
            th1_leu_all.append(t1l)

            if g_fl:
                d_fmin_all.append(min(float(np.linalg.norm(pos[gf] - pos[g_ho])) for gf in g_fl))
            if sub == "4-Cl":
                medoid_cl_candidates.append((rep_i, f_idx, dh, t1h, t2h, dpipi, cms_path, trj_path))

        print(f"[OK] Read {sub:5s} rep{rep_i} (702 eq frames)", flush=True)

    dh_a = np.array(d_his_all)
    t1_a = np.array(th1_his_all)
    t2_a = np.array(th2_his_all)
    pi_a = np.array(d_pipi_all)
    dl_a = np.array(d_leu_all)
    tl_a = np.array(th1_leu_all)

    if sub == "4-CF3":
        fm_a = np.array(d_fmin_all)
        c_mask = fm_a <= (1.47 + R_VDW_O + 0.25)
    else:
        fm_a = dh_a
        c_mask = dh_a <= (vdw_sum + 0.25)

    q15_mask = dh_a <= np.percentile(dh_a, 15.0)
    use_mask = c_mask if np.sum(c_mask) >= 30 else q15_mask
    mask_type = "vdW+0.25" if np.sum(c_mask) >= 30 else "Closest15%"

    rec = {
        "Substituent": sub,
        "Sum_vdW_A": vdw_sum,
        "Contact_Frames_vdW025_%": round(100.0 * float(np.mean(c_mask)), 2),
        "Basin_Rule": mask_type,
        "Basin_d_Med_A": round(float(np.median(dh_a[use_mask])), 3),
        "Basin_theta1_Med_Deg": round(float(np.median(t1_a[use_mask])), 1),
        "Basin_theta2_Med_Deg": round(float(np.median(t2_a[use_mask])), 1),
        "Basin_Fmin_Med_A": round(float(np.median(fm_a[use_mask])), 3),
        "AllEq_d_Med_A": round(float(np.median(dh_a)), 3),
        "AllEq_theta1_Med_Deg": round(float(np.median(t1_a)), 1),
        "AllEq_theta2_Med_Deg": round(float(np.median(t2_a)), 1),
        "AllEq_PiPi_Cent_Med_A": round(float(np.median(pi_a)), 3),
        "Trp23_Leu54_d_Med_A": round(float(np.median(dl_a)), 3),
        "Trp23_Leu54_theta1_Med_Deg": round(float(np.median(tl_a)), 1),
    }
    rows.append(rec)
    json_payload[sub] = rec

df = pd.DataFrame(rows)
csv_p = os.path.join(OUT_DIR, "md_pocket_geometries.csv")
json_p = os.path.join(OUT_DIR, "md_pocket_geometries.json")
df.to_csv(csv_p, index=False)
with open(json_p, "w", encoding="utf-8") as f:
    json.dump(json_payload, f, indent=2)

print("\n=== EXTRACTED MD POCKET GEOMETRIES (15-50 ns, 2106 frames/substituent) ===")
print(df.to_string(index=False))
print(f"\nSaved: {csv_p} and {json_p}")
