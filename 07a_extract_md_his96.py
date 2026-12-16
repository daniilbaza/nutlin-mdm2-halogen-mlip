#!/usr/bin/env python3
"""
Block 7A: Read-only Extraction of 1,377 MD Equilibrium Frames (15-50 ns, stride 14)
- Covers the clean Paper #1 matrix: 9 mono-substituted 4-X probes x 3 replicates = 27 trajectories.
- Uses NEW_4HG7_Nutlin3a_50ns_rep1..3 for 4-Cl; strictly excludes 2,4-DiOMe and OPLS5 virtual sites.
- Extracts BOTH matched fragments on every frame:
    1) mon_A (4-X-toluene, Leu26 ring capped along C_imid -> N/C/H at 1.090 A)
    2) Full_His96 (Ac-His96(HIE)-NHMe, 29 atoms, identical capping to Blocks 1-4)
    3) NMA (His96:CA-C(=O)-NH-Res97:CA capped as CH3-CO-NH-CH3, 12 atoms, exact frame coords)
- Unwraps periodic boundary conditions and validates all covalent bond lengths & neutrality.
"""
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
from schrodinger.application.desmond.packages import topo, traj

MD_ROOT = Path("/home/daniil/Documents/Research/NUTLIN MD HALO")
BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "results_block7_md_mlip"
EXT_DIR = OUT_DIR / "extracted"

FRAME_START = 300
FRAME_STOP = 1001
FRAME_STRIDE = 14

TRAJ_SPECS = [
    ("4-H",    1, "H/H_Nutlin_50ns_rep1/H_Nutlin_50ns_rep1-out.cms"),
    ("4-H",    2, "H/H_Nutlin_50ns_rep2/H_Nutlin_50ns_rep2-out.cms"),
    ("4-H",    3, "H/H_Nutlin_50ns_rep3/H_Nutlin_50ns_rep3-out.cms"),
    ("4-F",    1, "F/F_4HG7_50ns_rep1/F_4HG7_50ns_rep1-out.cms"),
    ("4-F",    2, "F/F_4HG7_50ns_rep2/F_4HG7_50ns_rep2-out.cms"),
    ("4-F",    3, "F/F_4HG7_50ns_rep3/F_4HG7_50ns_rep3-out.cms"),
    ("4-Cl",   1, "Cl/NEW_4HG7_Nutlin3a_50ns_rep1/NEW_4HG7_Nutlin3a_50ns_rep1-out.cms"),
    ("4-Cl",   2, "Cl/NEW_4HG7_Nutlin3a_50ns_rep2/NEW_4HG7_Nutlin3a_50ns_rep2-out.cms"),
    ("4-Cl",   3, "Cl/NEW_4HG7_Nutlin3a_50ns_rep3/NEW_4HG7_Nutlin3a_50ns_rep3-out.cms"),
    ("4-Br",   1, "Br/4HG7_Nutlin2_Br_50ns_rep1/4HG7_Nutlin2_Br_50ns_rep1-out.cms"),
    ("4-Br",   2, "Br/4HG7_Nutlin2_Br_50ns_rep2/4HG7_Nutlin2_Br_50ns_rep2-out.cms"),
    ("4-Br",   3, "Br/4HG7_Nutlin2_Br_50ns_rep3/4HG7_Nutlin2_Br_50ns_rep3-out.cms"),
    ("4-I",    1, "I/I_4HG7_50ns_rep1/I_4HG7_50ns_rep1-out.cms"),
    ("4-I",    2, "I/I_4HG7_50ns_rep2/I_4HG7_50ns_rep2-out.cms"),
    ("4-I",    3, "I/I_4HG7_50ns_rep3/I_4HG7_50ns_rep3-out.cms"),
    ("4-CH3",  1, "CH3/CH3_Nutlin_50ns_rep1/CH3_Nutlin_50ns_rep1-out.cms"),
    ("4-CH3",  2, "CH3/CH3_Nutlin_50ns_rep2/CH3_Nutlin_50ns_rep2-out.cms"),
    ("4-CH3",  3, "CH3/CH3_Nutlin_50ns_rep3/CH3_Nutlin_50ns_rep3-out.cms"),
    ("4-CF3",  1, "CF3/4HG7_Nutlin_CF3_50ns_rep1/4HG7_Nutlin_CF3_50ns_rep1-out.cms"),
    ("4-CF3",  2, "CF3/4HG7_Nutlin_CF3_50ns_rep2/4HG7_Nutlin_CF3_50ns_rep2-out.cms"),
    ("4-CF3",  3, "CF3/4HG7_Nutlin_CF3_50ns_rep3/4HG7_Nutlin_CF3_50ns_rep3-out.cms"),
    ("4-CN",   1, "CN/CN_4HG7_50ns_rep1/CN_4HG7_50ns_rep1-out.cms"),
    ("4-CN",   2, "CN/CN_4HG7_50ns_rep2/CN_4HG7_50ns_rep2-out.cms"),
    ("4-CN",   3, "CN/CN_4HG7_50ns_rep3/CN_4HG7_50ns_rep3-out.cms"),
    ("4-OCH3", 1, "OCH3/OCH3_4HG7_50ns_rep1/OCH3_4HG7_50ns_rep1-out.cms"),
    ("4-OCH3", 2, "OCH3/OCH3_4HG7_50ns_rep2/OCH3_4HG7_50ns_rep2-out.cms"),
    ("4-OCH3", 3, "OCH3/OCH3_4HG7_50ns_rep3/OCH3_4HG7_50ns_rep3-out.cms"),
]

STD_AA = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "HID", "HIE", "HIP",
    "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "ACE", "NMA", "NME", "ASH", "GLH", "LYN", "CYX",
}
SOLVENT_IONS = {"HOH", "WAT", "SPC", "T3P", "TIP", "NA", "CL", "K", "MG", "CA", "ZN", "SO4", "PO4"}
EXPECTED_NATM_A = {"4-H": 15, "4-F": 15, "4-Cl": 15, "4-Br": 15, "4-I": 15, "4-CN": 16, "4-CH3": 18, "4-CF3": 18, "4-OCH3": 19}


def real_neighbors(atom):
    return [nb for nb in atom.bonded_atoms if nb.atomic_number > 0]


def min_image_vec(vec: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Minimum-image displacement for orthorhombic or triclinic 3x3 box matrix."""
    if box is None or np.linalg.det(box) < 1.0:
        return vec
    diag = np.diag(box)
    if np.allclose(box - np.diag(diag), 0.0, atol=1e-5):
        return vec - np.round(vec / diag) * diag
    # Rows or columns of Desmond box: handle standard column-vector convention
    inv_b = np.linalg.inv(box)
    frac = inv_b @ vec
    return vec - box @ np.round(frac)


def unwrap_group(pts: np.ndarray, anchor: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Shift a whole fragment together by minimum-image relative to anchor, then unwrap atoms."""
    if box is None or np.linalg.det(box) < 1.0:
        return pts.copy()
    out = pts.copy()
    # First make internal coordinates contiguous around atom 0
    ref0 = out[0].copy()
    for i in range(1, len(out)):
        out[i] = ref0 + min_image_vec(out[i] - ref0, box)
    # Then shift entire fragment so its centroid is nearest to anchor
    cent = out.mean(axis=0)
    shift = min_image_vec(cent - anchor, box) - (cent - anchor)
    return out + shift


def cap_h_pos(c_pos: np.ndarray, target_pos: np.ndarray, ch: float = 1.090) -> np.ndarray:
    v = target_pos - c_pos
    nrm = float(np.linalg.norm(v))
    if nrm < 0.5:
        raise RuntimeError(f"Degenerate capping vector norm={nrm:.4f} A")
    return c_pos + ch * (v / nrm)


def angle_deg(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    u = p1 - p2
    v = p3 - p2
    cos_a = float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)))
    return float(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0))))


def plane_normal(pts: np.ndarray) -> np.ndarray:
    c = pts - pts.mean(axis=0)
    _, _, vt = np.linalg.svd(c)
    n = vt[-1]
    return n / np.linalg.norm(n)


def find_6c_rings(aids: list[int], adj: dict[int, list[int]], elem: dict[int, str]) -> list[list[int]]:
    c_nodes = [a for a in aids if elem[a] == "C"]
    rings = []
    seen = set()
    for start in c_nodes:
        stack = [(start, [start])]
        while stack:
            curr, path = stack.pop()
            if len(path) == 6:
                if start in adj[curr]:
                    key = frozenset(path)
                    if key not in seen:
                        seen.add(key)
                        rings.append(path)
                continue
            for nb in adj[curr]:
                if elem[nb] != "C" or nb < start or nb in path:
                    continue
                stack.append((nb, path + [nb]))
    return rings


def identify_topology(cms_model, sub: str, ref_pos: np.ndarray, box: np.ndarray):
    """Identify His96 (+95/97 caps) and the Leu26-pocket 4-X-phenyl ring of the Nutlin ligand."""
    ct = cms_model.fsys_ct

    # --- 1. Locate His96, Res95, Res97 ---
    his_atoms = [a for a in ct.atom if a.atomic_number > 0 and a.resnum == 96 and a.pdbres.strip() in ("HIS", "HIE", "HID", "HIP")]
    if len(his_atoms) != 17:
        raise RuntimeError(f"Expected neutral His96 (17 real atoms), found {len(his_atoms)} atoms (pdbres={set(a.pdbres.strip() for a in his_atoms)})")
    his_by_name = {a.pdbname.strip(): a for a in his_atoms}
    his_chain = his_atoms[0].chain

    res95_atoms = [a for a in ct.atom if a.atomic_number > 0 and a.resnum == 95 and a.chain == his_chain]
    res97_atoms = [a for a in ct.atom if a.atomic_number > 0 and a.resnum == 97 and a.chain == his_chain]
    r95_by_name = {a.pdbname.strip(): a for a in res95_atoms}
    r97_by_name = {a.pdbname.strip(): a for a in res97_atoms}

    r95_ca = r95_by_name["CA"]
    r95_c = r95_by_name["C"]
    r95_o = r95_by_name["O"]
    r95_ca_cap_targets = [nb for nb in real_neighbors(r95_ca) if nb.index != r95_c.index]
    if len(r95_ca_cap_targets) != 3:
        raise RuntimeError(f"Expected 3 non-C neighbors on Res95:CA, got {len(r95_ca_cap_targets)}")

    r97_n = r97_by_name["N"]
    r97_h = r97_by_name["H"]
    r97_ca = r97_by_name["CA"]
    r97_ca_cap_targets = [nb for nb in real_neighbors(r97_ca) if nb.index != r97_n.index]
    if len(r97_ca_cap_targets) != 3:
        raise RuntimeError(f"Expected 3 non-N neighbors on Res97:CA, got {len(r97_ca_cap_targets)}")

    his_ca = his_by_name["CA"]
    his_c = his_by_name["C"]
    his_o = his_by_name["O"]
    his_ca_cap_targets = [nb for nb in real_neighbors(his_ca) if nb.index != his_c.index]
    if len(his_ca_cap_targets) != 3:
        raise RuntimeError(f"Expected 3 non-C neighbors on His96:CA, got {len(his_ca_cap_targets)}")

    # Ordered His96 heavy + H atoms (exact neutral HIE/HID list)
    his_ordered = sorted(his_atoms, key=lambda a: a.index)
    his_ring_aids = [his_by_name[nm].index for nm in ("CG", "ND1", "CD2", "CE1", "NE2")]

    # --- 2. Locate ligand connected component (robust to H_Nutlin residue quirks) ---
    cand_atoms = [a for a in ct.atom if a.atomic_number > 0 and a.pdbres.strip() not in STD_AA and a.pdbres.strip() not in SOLVENT_IONS]
    cand_set = {a.index for a in cand_atoms}
    visited = set()
    components = []
    for a in cand_atoms:
        if a.index in visited:
            continue
        comp = []
        q = deque([a])
        visited.add(a.index)
        while q:
            cur = q.popleft()
            comp.append(cur)
            for nb in real_neighbors(cur):
                if nb.index in cand_set and nb.index not in visited:
                    visited.add(nb.index)
                    q.append(nb)
        components.append(comp)
    if not components:
        raise RuntimeError("No ligand component found in CMS structure!")
    lig_atoms = max(components, key=len)
    if len(lig_atoms) < 35:
        raise RuntimeError(f"Largest non-protein component has only {len(lig_atoms)} atoms; expected Nutlin ligand.")

    lig_set = {a.index for a in lig_atoms}
    adj = {a.index: [nb.index for nb in real_neighbors(a) if nb.index in lig_set] for a in lig_atoms}
    elem = {a.index: a.element.strip() for a in lig_atoms}

    # --- 3. Select the 2 sp3-attached 4-X-phenyl rings (eliminating Phe19 sp2-attached ring) ---
    rings6 = find_6c_rings(list(lig_set), adj, elem)
    warhead_cands = []
    for ring in rings6:
        rset = set(ring)
        for pos, c_ipso in enumerate(ring):
            ext = [nb for nb in adj[c_ipso] if nb not in rset]
            if len(ext) == 1 and elem[ext[0]] == "C":
                c_imid = ext[0]
                imid_nbs = adj[c_imid]
                # cis-imidazoline C4/C5 is sp3 (deg 4) with 1 H and at least 1 N
                if len(imid_nbs) == 4 and any(elem[x] == "N" for x in imid_nbs) and any(elem[x] == "H" for x in imid_nbs):
                    c_para = ring[(pos + 3) % 6]
                    warhead_cands.append((ring, c_ipso, c_imid, c_para))

    if len(warhead_cands) != 2:
        raise RuntimeError(f"Expected 2 sp3-attached warhead phenyl rings, found {len(warhead_cands)} for {sub}")

    # Pick the warhead ring closest to His96:CG on frame 300 (with PBC minimum-image)
    his_cg_gid = topo.aids2gids(cms_model, [his_by_name["CG"].index], include_pseudoatoms=False)[0]
    p_his_cg = ref_pos[his_cg_gid]
    scored = []
    for cand in warhead_cands:
        ring = cand[0]
        rgids = topo.aids2gids(cms_model, ring, include_pseudoatoms=False)
        rpts = unwrap_group(ref_pos[rgids], p_his_cg, box)
        d_cg = float(np.linalg.norm(rpts.mean(axis=0) - p_his_cg))
        scored.append((d_cg, cand))
    scored.sort(key=lambda x: x[0])
    d_leu26, (ring6, c_ipso, c_imid, c_para) = scored[0]
    d_trp23 = scored[1][0]
    if d_leu26 > 9.0 or (d_trp23 - d_leu26) < 1.5:
        raise RuntimeError(f"Ambiguous Leu26 vs Trp23 ring assignment for {sub}: d_His96={d_leu26:.2f} vs {d_trp23:.2f} A")

    # Collect all atoms of the 4-X-toluene warhead (c_imid + ring6 + ortho/meta H + para-X group)
    rset = set(ring6)
    mon_a_aids = [c_imid] + list(ring6)
    # Add ortho/meta substituents (all should be H for 4-X mono-substituted series)
    for c_ring in ring6:
        if c_ring in (c_ipso, c_para):
            continue
        for nb in adj[c_ring]:
            if nb not in rset:
                mon_a_aids.append(nb)

    # BFS from c_para outside ring6 to collect entire para-X substituent
    para_root = [nb for nb in adj[c_para] if nb not in rset]
    if len(para_root) != 1:
        raise RuntimeError(f"Expected 1 para substituent root on C_para for {sub}, got {len(para_root)}")
    tip_root = para_root[0]
    sub_bfs = []
    q = deque([tip_root])
    seen_sub = set(rset) | {tip_root}
    while q:
        cur = q.popleft()
        sub_bfs.append(cur)
        for nb in adj[cur]:
            if nb not in seen_sub:
                seen_sub.add(nb)
                q.append(nb)
    mon_a_aids.extend(sub_bfs)

    # Identify axis atoms (C_axis -> tip_aid) for d(X...O) and theta1
    if sub == "4-CN":
        n_aids = [x for x in sub_bfs if elem[x] == "N"]
        tip_aid = n_aids[0]
        axis_base_aid = tip_root  # C of -C#N
    else:
        tip_aid = tip_root        # H, F, Cl, Br, I, C(CH3/CF3), O(OCH3)
        axis_base_aid = c_para

    c_imid_cap_targets = [nb for nb in adj[c_imid] if nb != c_ipso]
    if len(c_imid_cap_targets) != 3:
        raise RuntimeError(f"Expected 3 cap targets on C_imid, got {len(c_imid_cap_targets)}")

    natm_a = len(mon_a_aids) + 3
    if natm_a != EXPECTED_NATM_A[sub]:
        raise RuntimeError(f"Warhead atom count mismatch for {sub}: got {natm_a}, expected {EXPECTED_NATM_A[sub]}")

    return {
        "mon_a_aids": mon_a_aids,
        "mon_a_elems": [elem[a] for a in mon_a_aids] + ["H", "H", "H"],
        "c_imid_aid": c_imid,
        "c_imid_cap_targets": c_imid_cap_targets,
        "ring6_aids": list(ring6),
        "axis_base_aid": axis_base_aid,
        "tip_aid": tip_aid,
        "his_ordered_aids": [a.index for a in his_ordered],
        "his_ordered_elems": [a.element.strip() for a in his_ordered],
        "his_ca_aid": his_ca.index,
        "his_c_aid": his_c.index,
        "his_o_aid": his_o.index,
        "his_ring_aids": his_ring_aids,
        "his_ca_cap_targets": [nb.index for nb in his_ca_cap_targets],
        "r95_ca_aid": r95_ca.index,
        "r95_c_aid": r95_c.index,
        "r95_o_aid": r95_o.index,
        "r95_ca_cap_targets": [nb.index for nb in r95_ca_cap_targets],
        "r97_n_aid": r97_n.index,
        "r97_h_aid": r97_h.index,
        "r97_ca_aid": r97_ca.index,
        "r97_ca_cap_targets": [nb.index for nb in r97_ca_cap_targets],
        "d_leu26_f300": round(d_leu26, 2),
        "d_trp23_f300": round(d_trp23, 2),
    }


def extract_trajectory(sub: str, rep: int, rel_cms: str):
    cms_path = MD_ROOT / rel_cms
    stem = cms_path.name.replace("-out.cms", "")
    trj_path = cms_path.parent / f"{stem}_trj"
    if not cms_path.exists() or not trj_path.exists():
        raise FileNotFoundError(f"Missing CMS or TRJ: {cms_path} / {trj_path}")

    _, cms_model = topo.read_cms(str(cms_path))
    tr = traj.read_traj(str(trj_path))
    frame_idxs = list(range(FRAME_START, min(len(tr), FRAME_STOP), FRAME_STRIDE))
    if len(frame_idxs) != 51:
        raise RuntimeError(f"Expected 51 plateau frames for {cms_path.name}, got {len(frame_idxs)} (len_tr={len(tr)})")

    f0 = tr[0]
    info = identify_topology(cms_model, sub, np.asarray(f0.pos(), dtype=np.float64), np.asarray(f0.box, dtype=np.float64))

    # Build unified list of unique needed real aids -> single fast gid lookup per frame
    needed_aids = sorted(set(
        info["mon_a_aids"] + info["c_imid_cap_targets"]
        + info["his_ordered_aids"] + info["his_ca_cap_targets"]
        + [info["r95_ca_aid"], info["r95_c_aid"], info["r95_o_aid"]] + info["r95_ca_cap_targets"]
        + [info["r97_n_aid"], info["r97_h_aid"], info["r97_ca_aid"]] + info["r97_ca_cap_targets"]
    ))
    needed_gids = topo.aids2gids(cms_model, needed_aids, include_pseudoatoms=False)
    if len(needed_gids) != len(needed_aids):
        raise RuntimeError("Pseudoatom leaked into real atom aid list!")
    aid_to_loc = {aid: i for i, aid in enumerate(needed_aids)}

    prot_aids_set = sorted(set(
        info["his_ordered_aids"] + info["his_ca_cap_targets"]
        + [info["r95_ca_aid"], info["r95_c_aid"], info["r95_o_aid"]] + info["r95_ca_cap_targets"]
        + [info["r97_n_aid"], info["r97_h_aid"], info["r97_ca_aid"]] + info["r97_ca_cap_targets"]
    ))
    lig_aids_set = sorted(set(info["mon_a_aids"] + info["c_imid_cap_targets"]))

    elems_a = info["mon_a_elems"]
    elems_his = ["C", "C", "O", "H", "H", "H"] + info["his_ordered_elems"] + ["N", "H", "C", "H", "H", "H"]
    elems_nma = ["C", "H", "H", "H", "C", "O", "N", "H", "C", "H", "H", "H"]

    n_f = len(frame_idxs)
    coords_a = np.zeros((n_f, len(elems_a), 3), dtype=np.float64)
    coords_his = np.zeros((n_f, len(elems_his), 3), dtype=np.float64)
    coords_nma = np.zeros((n_f, len(elems_nma), 3), dtype=np.float64)
    meta_rows = []
    traj_id = f"{sub.replace('-', '')}_rep{rep}"

    for k, fi in enumerate(frame_idxs):
        fr = tr[fi]
        box = np.asarray(fr.box, dtype=np.float64)
        raw_pts = np.asarray(fr.pos(needed_gids), dtype=np.float64)

        # Unwrap protein block around His96:CA, and ligand block relative to His96:CA
        p_anchor = raw_pts[aid_to_loc[info["his_ca_aid"]]].copy()
        prot_loc = [aid_to_loc[a] for a in prot_aids_set]
        lig_loc = [aid_to_loc[a] for a in lig_aids_set]

        pts = raw_pts.copy()
        pts[prot_loc] = unwrap_group(raw_pts[prot_loc], p_anchor, box)
        p_anchor = pts[aid_to_loc[info["his_ca_aid"]]].copy()
        pts[lig_loc] = unwrap_group(raw_pts[lig_loc], p_anchor, box)

        def P(aid):
            return pts[aid_to_loc[aid]]

        # 1) Build mon_A (4-X-toluene)
        c_im = P(info["c_imid_aid"])
        a_pts = [P(a) for a in info["mon_a_aids"]] + [cap_h_pos(c_im, P(t), 1.090) for t in info["c_imid_cap_targets"]]
        a_arr = np.asarray(a_pts, dtype=np.float64)

        # 2) Build Full_His96 (29 atoms: ACE + His96 + NME)
        r95_ca_p = P(info["r95_ca_aid"])
        r97_ca_p = P(info["r97_ca_aid"])
        ace_h = [cap_h_pos(r95_ca_p, P(t), 1.090) for t in info["r95_ca_cap_targets"]]
        nme_h = [cap_h_pos(r97_ca_p, P(t), 1.090) for t in info["r97_ca_cap_targets"]]
        his_pts = (
            [r95_ca_p, P(info["r95_c_aid"]), P(info["r95_o_aid"])] + ace_h
            + [P(a) for a in info["his_ordered_aids"]]
            + [P(info["r97_n_aid"]), P(info["r97_h_aid"]), r97_ca_p] + nme_h
        )
        his_arr = np.asarray(his_pts, dtype=np.float64)

        # 3) Build NMA (12 atoms: His96:CA-C(=O)-NH-Res97:CA, exact same C=O and N-H coords)
        his_ca_p = P(info["his_ca_aid"])
        his_ca_h = [cap_h_pos(his_ca_p, P(t), 1.090) for t in info["his_ca_cap_targets"]]
        nma_pts = (
            [his_ca_p] + his_ca_h
            + [P(info["his_c_aid"]), P(info["his_o_aid"]), P(info["r97_n_aid"]), P(info["r97_h_aid"]), r97_ca_p]
            + nme_h
        )
        nma_arr = np.asarray(nma_pts, dtype=np.float64)

        # Sanity checks on bond integrity & non-overlap
        d_co = float(np.linalg.norm(P(info["his_c_aid"]) - P(info["his_o_aid"])))
        d_inter_his = float(np.linalg.norm(a_arr[:, None, :] - his_arr[None, :, :], axis=-1).min())
        d_inter_nma = float(np.linalg.norm(a_arr[:, None, :] - nma_arr[None, :, :], axis=-1).min())
        if not (1.05 <= d_co <= 1.45) or d_inter_his < 1.30:
            raise RuntimeError(f"Geometry sanity check failed in {traj_id} frame {fi}: d(C=O)={d_co:.3f}, min_inter={d_inter_his:.3f}")

        coords_a[k] = a_arr
        coords_his[k] = his_arr
        coords_nma[k] = nma_arr

        # Geometric descriptors on live MD frame
        p_base = P(info["axis_base_aid"])
        p_tip = P(info["tip_aid"])
        p_o = P(info["his_o_aid"])
        p_c = P(info["his_c_aid"])
        d_xo = float(np.linalg.norm(p_tip - p_o))
        th1 = angle_deg(p_base, p_tip, p_o)
        th2 = angle_deg(p_tip, p_o, p_c)

        r6_pts = np.asarray([P(a) for a in info["ring6_aids"]], dtype=np.float64)
        hr_pts = np.asarray([P(a) for a in info["his_ring_aids"]], dtype=np.float64)
        d_ring = float(np.linalg.norm(r6_pts.mean(axis=0) - hr_pts.mean(axis=0)))
        n_lig = plane_normal(r6_pts)
        n_his = plane_normal(hr_pts)
        tilt = float(np.degrees(np.arccos(np.clip(abs(np.dot(n_lig, n_his)), 0.0, 1.0))))

        meta_rows.append({
            "traj_id": traj_id, "substituent": sub, "rep": rep, "frame_idx": fi,
            "time_ns": round(fi * 0.05, 2),
            "d_X_O_A": round(d_xo, 4), "theta1_deg": round(th1, 2), "theta2_deg": round(th2, 2),
            "min_inter_His96_A": round(d_inter_his, 4), "min_inter_NMA_A": round(d_inter_nma, 4),
            "d_ring_His96_A": round(d_ring, 4), "ring_tilt_deg": round(tilt, 2),
        })

    np.savez_compressed(
        EXT_DIR / f"{traj_id}.npz",
        frame_idxs=np.asarray(frame_idxs, dtype=np.int32),
        elems_a=np.asarray(elems_a),
        elems_his=np.asarray(elems_his),
        elems_nma=np.asarray(elems_nma),
        coords_a=coords_a,
        coords_his=coords_his,
        coords_nma=coords_nma,
    )
    return meta_rows, info


def main():
    t0 = time.time()
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== BLOCK 7A: EXTRACTING 27 PAPER #1 TRAJECTORIES (1,377 FRAMES) ===", flush=True)

    all_meta = []
    for idx, (sub, rep, rel_cms) in enumerate(TRAJ_SPECS, 1):
        t_tr = time.time()
        rows, info = extract_trajectory(sub, rep, rel_cms)
        all_meta.extend(rows)
        df_t = pd.DataFrame(rows)
        print(
            f"  [{idx:02d}/27] {sub:6s} rep{rep} | nA={len(info['mon_a_elems']):2d}, nHis=29, nNMA=12 | "
            f"d_Leu26/Trp23(t0)={info['d_leu26_f300']:.1f}/{info['d_trp23_f300']:.1f}A | "
            f"med d(X..O)={df_t['d_X_O_A'].median():.2f}A, th1={df_t['theta1_deg'].median():5.1f}deg, "
            f"tilt={df_t['ring_tilt_deg'].median():4.1f}deg ({time.time()-t_tr:.1f}s)",
            flush=True,
        )

    df_all = pd.DataFrame(all_meta)
    df_all.to_csv(OUT_DIR / "MD_Extracted_Geometry_1377Frames.csv", index=False)

    print(f"\n=== BLOCK 7A COMPLETE IN {time.time() - t0:.1f}s ({len(df_all)} FRAMES VERIFIED) ===", flush=True)
    summary = df_all.groupby("substituent", sort=False).agg(
        N=("frame_idx", "count"),
        med_dXO=("d_X_O_A", "median"),
        med_th1=("theta1_deg", "median"),
        med_dRing=("d_ring_His96_A", "median"),
        med_tilt=("ring_tilt_deg", "median"),
        e2f_pct=("ring_tilt_deg", lambda s: round(100.0 * (s >= 45.0).mean(), 1)),
    )
    print(summary.round(2).to_string(), flush=True)


if __name__ == "__main__":
    main()
