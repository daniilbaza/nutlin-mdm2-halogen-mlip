#!/usr/bin/env python3
"""
Step 1b: Append 4-H, 4-OCH3, and 2,4-DiOMe (out conformer) to Full_His96 series
directly from Jaguar wB97X-D/def2-TZVPD optimized .out files and 1.pdb (4HG7).
Updates dimer_manifest.json (92 -> 95 dimers) without altering existing entries.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MONO_DIR = BASE_DIR / "structures" / "monomers"
DIMER_DIR = BASE_DIR / "structures" / "dimers"
JAG_DIR = Path("/home/daniil/Documents/Research/NUTLIN MD HALO/JAGUAR_DFT_MONOMERS/jag_batch_opt_wB97X-D_DEF2-TZVPD")

EXTRA_SPECS = [
    ("4-H",       "4H",       "01_4-H_loner01.out"),
    ("4-OCH3",    "4OCH3",    "09_4-OCH3_loner09.out"),
    ("2,4-DiOMe", "24DiOMe",  "10_24-DiOMe_loner10.out"),
]


def parse_jaguar_final_geom(out_path):
    txt = Path(out_path).read_text(encoding="utf-8", errors="replace")
    matches = list(re.finditer(r"final geometry:\s*\n\s*angstroms\s*\n\s*atom\s+x\s+y\s+z\s*\n", txt, re.I))
    if not matches:
        matches = list(re.finditer(r"new geometry:\s*\n\s*angstroms\s*\n\s*atom\s+x\s+y\s+z\s*\n", txt, re.I))
    if not matches:
        raise RuntimeError(f"Geometry block not found in {out_path}")
    start = matches[-1].end()
    atoms = []
    for line in txt[start:].splitlines():
        s = line.strip()
        if not s:
            break
        parts = s.split()
        if len(parts) >= 4:
            el = re.sub(r"\d+$", "", parts[0])
            atoms.append([el, float(parts[1]), float(parts[2]), float(parts[3])])
    return atoms


def find_toluene_scaffold(atoms):
    pts = np.array([[x, y, z] for _, x, y, z in atoms], dtype=np.float64)
    els = [r[0] for r in atoms]
    n = len(atoms)
    cov = {"H": 0.35, "C": 0.77, "N": 0.75, "O": 0.73, "F": 0.72, "Cl": 0.99, "Br": 1.14, "I": 1.33}
    adj = {i: [] for i in range(n)}
    for i in range(n):
        for j in range(i + 1, n):
            if np.linalg.norm(pts[i] - pts[j]) < cov.get(els[i], 0.8) + cov.get(els[j], 0.8) + 0.35:
                adj[i].append(j)
                adj[j].append(i)

    ring6 = None
    c_nodes = [i for i in range(n) if els[i] == "C"]

    def dfs(path):
        nonlocal ring6
        if ring6 is not None:
            return
        for nb in adj[path[-1]]:
            if nb == path[0] and len(path) == 6:
                ring6 = list(path)
                return
            if nb in c_nodes and nb not in path and len(path) < 6:
                dfs(path + [nb])

    for s in c_nodes:
        dfs([s])
        if ring6 is not None:
            break
    ring_set = set(ring6)

    c_ipso_pos, c_me_idx = None, None
    for pos, ci in enumerate(ring6):
        for nb in adj[ci]:
            if nb not in ring_set and els[nb] == "C":
                if sum(1 for k in adj[nb] if els[k] == "H") == 3:
                    c_ipso_pos, c_me_idx = pos, nb
                    break
        if c_ipso_pos is not None:
            break

    r_fwd = [ring6[(c_ipso_pos + k) % 6] for k in range(6)]
    r_rev = [ring6[(c_ipso_pos - k) % 6] for k in range(6)]

    def has_heavy_sub(ci):
        return any(nb not in ring_set and els[nb] != "H" for nb in adj[ci])

    # Place ortho-OCH3 (if present) at r_ord[5] -> maps to C17 ('out' conformer in 4HG7)
    if has_heavy_sub(r_fwd[1]) and not has_heavy_sub(r_fwd[5]):
        r_ord, has_ortho = r_rev, True
    elif has_heavy_sub(r_fwd[5]):
        r_ord, has_ortho = r_fwd, True
    else:
        r_ord, has_ortho = r_fwd, False

    c_para = r_ord[3]
    tip_idx = [nb for nb in adj[c_para] if nb not in ring_set][0]
    return [c_me_idx] + r_ord, tip_idx, has_ortho


def kabsch_align(mrows, r7_idx, q_ref):
    pts = np.array([[r[1], r[2], r[3]] for r in mrows])
    p_sub = pts[r7_idx]
    cp, cq = p_sub.mean(axis=0), q_ref.mean(axis=0)
    u, _, vt = np.linalg.svd((p_sub - cp).T @ (q_ref - cq))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    aln = (pts - cp) @ rot.T + cq
    rmsd = float(np.sqrt(np.mean(np.sum((aln[r7_idx] - q_ref) ** 2, axis=1))))
    return [[mrows[i][0], float(aln[i, 0]), float(aln[i, 1]), float(aln[i, 2])] for i in range(len(mrows))], rmsd


def min_inter_pair(mon_a, mon_b, b_labels):
    pa = np.array([[x, y, z] for _, x, y, z in mon_a])
    pb = np.array([[x, y, z] for _, x, y, z in mon_b])
    dmat = np.linalg.norm(pa[:, None, :] - pb[None, :, :], axis=-1)
    i, j = np.unravel_index(np.argmin(dmat), dmat.shape)
    return float(dmat[i, j]), f"{mon_a[i][0]}{i+1}--{b_labels[j]}"


def write_xyz(path, comment, atoms):
    lines = [str(len(atoms)), comment] + [f"{el:<3s} {x:12.6f} {y:12.6f} {z:12.6f}" for el, x, y, z in atoms]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    manifest_p = BASE_DIR / "dimer_manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    ref_his_entry = next(r for r in manifest if r["series"] == "Full_His96")
    his96_labels = ref_his_entry["his96_labels"]
    idx_o_his = his96_labels.index("HIS96_O")

    his_lines = (MONO_DIR / "Ac_His96_HIE_NHMe_4HG7.xyz").read_text(encoding="utf-8").splitlines()[2:]
    his96_b = [[p[0], float(p[1]), float(p[2]), float(p[3])] for p in (ln.split() for ln in his_lines if ln.strip())]

    pdb = {}
    for line in (BASE_DIR / "1.pdb").read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(("ATOM  ", "HETATM")) and line[16].strip() in ("", "A"):
            pdb[(int(line[22:26]), line[12:16].strip())] = np.array(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            )
    q1 = np.array([pdb[(201, a)] for a in ("C11", "C12", "C13", "C14", "C15", "C16", "C17")])
    q2 = np.array([pdb[(201, a)] for a in ("C11", "C12", "C17", "C16", "C15", "C14", "C13")])

    existing_ids = {r["dimer_id"] for r in manifest}
    for sub, tag, fname in EXTRA_SPECS:
        out_p = JAG_DIR / fname
        if not out_p.exists():
            raise FileNotFoundError(f"Missing Jaguar output: {out_p}")
        atoms = parse_jaguar_final_geom(out_p)
        write_xyz(MONO_DIR / f"{tag}_Jaguar_opt.xyz", f"{sub} Jaguar wB97X-D/def2-TZVPD", atoms)
        r7, tip_idx, has_ortho = find_toluene_scaffold(atoms)

        if has_ortho:
            # Strict 'out' conformer: map ortho-OCH3 carbon (r7[6]) onto C17 (q1[6])
            best_a, best_rmsd = kabsch_align(atoms, r7, q1)
        else:
            a1, r1 = kabsch_align(atoms, r7, q1)
            a2, r2 = kabsch_align(atoms, r7, q2)
            d1, _ = min_inter_pair(a1, his96_b, his96_labels)
            d2, _ = min_inter_pair(a2, his96_b, his96_labels)
            best_a, best_rmsd = (a1, r1) if d1 >= d2 else (a2, r2)

        d_min, pair_lbl = min_inter_pair(best_a, his96_b, his96_labels)
        d_xo = float(np.linalg.norm(np.array(best_a[tip_idx][1:]) - np.array(his96_b[idx_o_his][1:])))
        dimer_id = f"FullHis96_{tag}_4HG7"
        xyz_name = f"{dimer_id}.xyz"
        write_xyz(DIMER_DIR / xyz_name, f"{dimer_id} | {sub} | FullHis96_4HG7 | d={d_xo:.3f}", best_a + his96_b)

        rec = {
            "dimer_id": dimer_id,
            "xyz_file": f"structures/dimers/{xyz_name}",
            "series": "Full_His96",
            "substituent": sub,
            "regime": "FullHis96_4HG7",
            "n_monA": len(best_a),
            "n_monB": len(his96_b),
            "idx_tip_A": int(tip_idx),
            "idx_o_B": int(len(best_a) + idx_o_his),
            "d_axis_A": round(d_xo, 3),
            "theta1_deg": 0.0,
            "theta2_deg": 0.0,
            "min_inter_A": round(d_min, 3),
            "kabsch_rmsd_A": round(best_rmsd, 4),
            "his96_labels": his96_labels,
        }
        if dimer_id in existing_ids:
            manifest = [rec if r["dimer_id"] == dimer_id else r for r in manifest]
        else:
            manifest.append(rec)
        print(f"  [ADDED] {dimer_id:24s} ({len(best_a)+len(his96_b)} atoms) | Kabsch RMSD={best_rmsd:.4f} A | "
              f"d(Tip..O)={d_xo:.3f} A | min_inter={d_min:.3f} A ({pair_lbl})", flush=True)

    manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    df_man = pd.DataFrame([{k: v for k, v in r.items() if k != "his96_labels"} for r in manifest])
    df_man.to_csv(BASE_DIR / "dimer_manifest_summary.csv", index=False)
    print(f"Updated manifest: {len(manifest)} total dimers.")


if __name__ == "__main__":
    main()
