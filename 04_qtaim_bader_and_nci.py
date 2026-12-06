#!/usr/bin/env python3
"""
Block 4: Analytical PySCF QTAIM Bader Topology (42 Key Dimers) + 3D NCI .cube Grids (11 Systems).
- Engine: PySCF 2.15.1 ONLY (HYB_GGA_XC_WB97X_D, grids.level=4, conv_tol=1e-9). No Psi4.
- Non-iodine (H,C,N,O,F,Cl,Br): all-electron def2-TZVPD + DF auxbasis="def2-universal-jkfit".
- Iodine (7 dimers): strictly all-electron (Z=53, ecp=None) scalar-relativistic sfx2c1e with
  I: x2c-TZVPPall (via basis_set_exchange) + light: def2-TZVPD, and DF auxbasis
  I: aug_etb(beta=1.8) + light: def2-universal-jkfit (eliminates -49,963 kcal/mol core-DF bug).
- Analytical QTAIM via eval_gto('GTOval_sph_deriv2', ...) + adaptive RK4 bond-path tracing.
  NO Espinosa E_EML formula. Strict |grad rho| < 1e-8 and signature (3,-1).
- 3D NCI .cube pairs (RDG & sign(lambda2)*rho, Bohr) for Maestro / VMD / ChimeraX.
"""
import gc, hashlib, json, os, shutil, subprocess, sys, time, zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

BOHR_TO_ANG = 0.529177210903
ANG_TO_BOHR = 1.0 / BOHR_TO_ANG
RDG_PREFACTOR = 1.0 / (2.0 * ((3.0 * np.pi * np.pi) ** (1.0 / 3.0)))

XC_NAME = "HYB_GGA_XC_WB97X_D"
GRIDS_LEVEL = 4
SCF_CONV_TOL = 1e-9
SCF_MAX_CYCLE = 150
IODINE_X2C_BASIS = "x2c-TZVPPall"
IODINE_ETB_BETA = 1.8
METHOD_VERSION = "pyscf215_wb97xd_qtaim_ae_x2ctzvppall_etb18_v1"

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "results_block4_qtaim_nci"
CACHE_DIR = OUT_DIR / "cache"
LOG_DIR = OUT_DIR / "logs"
CUBE_DIR = OUT_DIR / "nci_cubes"
RAM_SCRATCH_ROOT = Path("/dev/shm/pyscf_nutlin_block4")
DISK_SCRATCH_ROOT = BASE_DIR / "scratch_block4_large"

NCI_TARGETS = {
    "NMA_4F_Pocket_MD", "NMA_4Cl_Pocket_MD", "NMA_4Br_Pocket_MD",
    "NMA_4I_Pocket_MD", "NMA_4CH3_Pocket_MD", "NMA_4CN_Pocket_MD",
    "NMA_4I_Scan180_086", "NMA_C6F5I_Ref_180",
    "FullHis96_4Cl_4HG7", "FullHis96_4I_4HG7", "FullHis96_24DiOMe_4HG7",
}
ATOMIC_Z = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "Cl": 17, "Br": 35, "I": 53}
VDW_RADII_A = {"H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47, "Cl": 1.75, "Br": 1.85, "I": 1.98}
COV_RADII_A = {"H": 0.35, "C": 0.77, "N": 0.75, "O": 0.73, "F": 0.72, "Cl": 0.99, "Br": 1.14, "I": 1.33}
DEFAULT_HIS96_LABELS = [
    "ACE_CMe", "ACE_C", "ACE_O", "ACE_H1", "ACE_H2", "ACE_H3",
    "HIS96_N", "HIS96_H", "HIS96_CA", "HIS96_HA", "HIS96_CB", "HIS96_HB2", "HIS96_HB3",
    "HIS96_CG", "HIS96_ND1", "HIS96_CD2", "HIS96_HD2", "HIS96_CE1", "HIS96_HE1",
    "HIS96_NE2", "HIS96_HE2", "HIS96_C", "HIS96_O",
    "NME_N", "NME_H", "NME_CMe", "NME_H1", "NME_H2", "NME_H3",
]
HIS96_IMID_HEAVY = {"HIS96_CG", "HIS96_ND1", "HIS96_CD2", "HIS96_CE1", "HIS96_NE2"}
HIS96_IMID_H = {"HIS96_HD2", "HIS96_HE1", "HIS96_HE2"}


def atomic_write_json(path: Path, payload: dict):
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def read_xyz(xyz_path: Path):
    atoms = []
    for ln in xyz_path.read_text(encoding="utf-8").splitlines()[2:]:
        p = ln.strip().split()
        if p:
            atoms.append([p[0], float(p[1]), float(p[2]), float(p[3])])
    return atoms


def load_iodine_x2c_basis():
    from pyscf import gto
    try:
        return gto.basis.load(IODINE_X2C_BASIS.lower(), "I")
    except Exception:
        pass
    try:
        import basis_set_exchange as bse
        return gto.basis.parse(bse.get_basis(IODINE_X2C_BASIS, elements=["I"], fmt="nwchem"))
    except Exception as exc:
        raise RuntimeError(
            f"Basis '{IODINE_X2C_BASIS}' for I (Z=53) unavailable. Run: pip install basis-set-exchange\n"
            f"Original error: {type(exc).__name__}: {exc}"
        ) from exc


def build_mol_and_aux(atoms, max_memory_mb, log_path=None, verbose=0):
    from pyscf import df, gto
    elements = sorted({a[0] for a in atoms})
    has_i = "I" in elements
    atom_spec = [(el, (x, y, z)) for el, x, y, z in atoms]
    if has_i:
        i_bas = load_iodine_x2c_basis()
        basis = {el: (i_bas if el == "I" else "def2-tzvpd") for el in elements}
        b_desc = f"sfx2c1e / I:{IODINE_X2C_BASIS}(AE) + light:def2-TZVPD"
    else:
        basis = "def2-tzvpd"
        b_desc = "def2-TZVPD (AE)"

    mol = gto.M(
        atom=atom_spec, unit="Angstrom", basis=basis, ecp=None,
        charge=0, spin=0, symmetry=False, max_memory=max_memory_mb,
        verbose=verbose, output=str(log_path) if log_path is not None else None,
    )
    exp_nelec = sum(ATOMIC_Z[a[0]] for a in atoms)
    if len(mol._ecpbas) != 0 or mol.nelectron != exp_nelec:
        raise RuntimeError(f"All-electron check failed: nelec={mol.nelectron} (exp {exp_nelec}), ecp={len(mol._ecpbas)}")

    if has_i:
        etb = df.addons.aug_etb(mol, beta=IODINE_ETB_BETA)
        auxbasis = {el: (etb["I"] if el == "I" else "def2-universal-jkfit") for el in elements}
        a_desc = f"I:aug_etb(beta={IODINE_ETB_BETA}) + light:def2-universal-jkfit"
    else:
        auxbasis = "def2-universal-jkfit"
        a_desc = "def2-universal-jkfit"

    auxmol = df.addons.make_auxmol(mol, auxbasis=auxbasis)
    return mol, auxmol, auxbasis, has_i, b_desc, a_desc


def estimate_2x_cderi_bytes(atoms):
    mol, auxmol, _, _, _, _ = build_mol_and_aux(atoms, max_memory_mb=2000, verbose=0)
    nao, naux = int(mol.nao), int(auxmol.nao)
    return nao, naux, int(2 * naux * (nao * (nao + 1) // 2) * 8 * 1.15)


def build_bond_graph(atoms):
    pts = np.array([[x, y, z] for _, x, y, z in atoms], dtype=np.float64)
    els = [a[0] for a in atoms]
    adj = {i: [] for i in range(len(atoms))}
    for i in range(len(atoms)):
        for j in range(i + 1, len(atoms)):
            cut = COV_RADII_A.get(els[i], 0.80) + COV_RADII_A.get(els[j], 0.80) + 0.35
            if np.linalg.norm(pts[i] - pts[j]) <= cut:
                adj[i].append(j); adj[j].append(i)
    return adj


def find_ring_atoms(atoms, idx_range, ring_size):
    adj = build_bond_graph(atoms)
    allowed = {i for i in idx_range if atoms[i][0] in ("C", "N")}
    ring = None
    def dfs(path):
        nonlocal ring
        if ring is not None:
            return
        for nb in adj[path[-1]]:
            if nb == path[0] and len(path) == ring_size:
                ring = set(path); return
            if nb in allowed and nb not in path and len(path) < ring_size:
                dfs(path + [nb])
    for s in sorted(allowed):
        dfs([s])
        if ring is not None:
            break
    return ring or set()


def eval_qtaim_batch(mol, m_occ, pts_bohr):
    """Exact analytical rho, grad, Hessian, Laplacian, G, V, H via GTOval_sph_deriv2."""
    ao = mol.eval_gto("GTOval_sph_deriv2", pts_bohr)
    psi = np.einsum("knm,mi->kni", ao, m_occ, optimize=True)
    p0, px, py, pz = psi[0], psi[1], psi[2], psi[3]
    rho = np.sum(p0 * p0, axis=1)
    grad = np.column_stack([
        2.0 * np.sum(p0 * px, axis=1),
        2.0 * np.sum(p0 * py, axis=1),
        2.0 * np.sum(p0 * pz, axis=1),
    ])
    hxx = 2.0 * np.sum(psi[4] * p0 + px * px, axis=1)
    hxy = 2.0 * np.sum(psi[5] * p0 + px * py, axis=1)
    hxz = 2.0 * np.sum(psi[6] * p0 + px * pz, axis=1)
    hyy = 2.0 * np.sum(psi[7] * p0 + py * py, axis=1)
    hyz = 2.0 * np.sum(psi[8] * p0 + py * pz, axis=1)
    hzz = 2.0 * np.sum(psi[9] * p0 + pz * pz, axis=1)
    hess = np.empty((pts_bohr.shape[0], 3, 3), dtype=np.float64)
    hess[:, 0, 0] = hxx; hess[:, 1, 1] = hyy; hess[:, 2, 2] = hzz
    hess[:, 0, 1] = hess[:, 1, 0] = hxy
    hess[:, 0, 2] = hess[:, 2, 0] = hxz
    hess[:, 1, 2] = hess[:, 2, 1] = hyz
    lap = hxx + hyy + hzz
    g_kin = 0.5 * np.sum(px * px + py * py + pz * pz, axis=1)
    v_pot = 0.25 * lap - 2.0 * g_kin
    return rho, grad, hess, lap, g_kin, v_pot, g_kin + v_pot


def eval_rho_grad_batch(mol, m_occ, pts_bohr):
    ao = mol.eval_gto("GTOval_sph_deriv1", pts_bohr)
    psi = np.einsum("knm,mi->kni", ao, m_occ, optimize=True)
    p0 = psi[0]
    rho = np.sum(p0 * p0, axis=1)
    grad = np.column_stack([
        2.0 * np.sum(p0 * psi[1], axis=1),
        2.0 * np.sum(p0 * psi[2], axis=1),
        2.0 * np.sum(p0 * psi[3], axis=1),
    ])
    return rho, grad


def generate_intermolecular_seeds(atoms, n_mon_a, idx_tip_a, idx_o_b):
    coords_a = np.array([[x, y, z] for _, x, y, z in atoms], dtype=np.float64)
    coords_b = coords_a * ANG_TO_BOHR
    els = [a[0] for a in atoms]
    n_tot = len(atoms)
    seeds = [(1.0 - f) * coords_b[idx_tip_a] + f * coords_b[idx_o_b] for f in (0.35, 0.45, 0.50, 0.55, 0.65)]

    best_d, best_mid = 1e9, None
    for i in range(n_mon_a):
        ri = VDW_RADII_A.get(els[i], 1.70)
        for j in range(n_mon_a, n_tot):
            d_ang = float(np.linalg.norm(coords_a[i] - coords_a[j]))
            if d_ang < best_d:
                best_d, best_mid = d_ang, 0.5 * (coords_b[i] + coords_b[j])
            if d_ang > 6.2:
                continue
            f_vdw = ri / (ri + VDW_RADII_A.get(els[j], 1.70))
            pi, pj = coords_b[i], coords_b[j]
            seeds.extend([(1.0 - f_vdw) * pi + f_vdw * pj, 0.5 * (pi + pj)])
            if d_ang <= 5.2:
                seeds.extend([0.62 * pi + 0.38 * pj, 0.38 * pi + 0.62 * pj])

    if best_mid is not None:
        for dx in (-0.4, 0.0, 0.4):
            for dy in (-0.4, 0.0, 0.4):
                for dz in (-0.4, 0.0, 0.4):
                    seeds.append(best_mid + np.array([dx, dy, dz]))

    ring_a = find_ring_atoms(atoms, range(0, n_mon_a), 6)
    ring_b = find_ring_atoms(atoms, range(n_mon_a, n_tot), 5)
    if ring_a and ring_b:
        ca, cb = coords_b[sorted(ring_a)].mean(axis=0), coords_b[sorted(ring_b)].mean(axis=0)
        seeds.extend([(1.0 - f) * ca + f * cb for f in (0.40, 0.50, 0.60)])
        seeds.extend([0.5 * (coords_b[i] + cb) for i in sorted(ring_a)])
        seeds.extend([0.5 * (ca + coords_b[j]) for j in sorted(ring_b)])

    kept = []
    for p in np.array(seeds, dtype=np.float64):
        if not kept or np.min(np.linalg.norm(np.array(kept) - p[None, :], axis=1)) > 0.15:
            kept.append(p)
    return np.array(kept, dtype=np.float64)


def search_bcps_vectorized(mol, m_occ, seeds_bohr, max_iter=90, tol=1e-10, max_step=0.20):
    pts = seeds_bohr.copy()
    active = np.ones(len(pts), dtype=bool)
    converged = np.zeros(len(pts), dtype=bool)
    atom_b = mol.atom_coords(unit="Bohr")
    bmin, bmax = atom_b.min(axis=0) - 5.0, atom_b.max(axis=0) + 5.0

    for _ in range(max_iter):
        idx = np.where(active)[0]
        if len(idx) == 0:
            break
        rho, grad, hess, _, _, _, _ = eval_qtaim_batch(mol, m_occ, pts[idx])
        gnorm = np.linalg.norm(grad, axis=1)
        done = gnorm < tol
        if np.any(done):
            converged[idx[done]] = True
            active[idx[done]] = False
        rem = ~done
        if not np.any(rem):
            break

        r_idx, g_r, h_r, rho_r = idx[rem], grad[rem], hess[rem], rho[rem]
        oob = (rho_r < 1e-9) | np.any(pts[r_idx] < bmin[None, :], axis=1) | np.any(pts[r_idx] > bmax[None, :], axis=1)
        if np.any(oob):
            active[r_idx[oob]] = False
        keep = ~oob
        if not np.any(keep):
            break
        r_idx, g_r, h_r = r_idx[keep], g_r[keep], h_r[keep]

        w, v = np.linalg.eigh(h_r)
        g_eig = np.einsum("nji,nj->ni", v, g_r)
        in_bcp = (w[:, 0] < -1e-9) & (w[:, 1] < -1e-9) & (w[:, 2] > 1e-9)
        step_eig = np.zeros_like(g_eig)
        if np.any(in_bcp):
            step_eig[in_bcp] = -g_eig[in_bcp] / w[in_bcp]
        out = ~in_bcp
        if np.any(out):
            wo, go = w[out], g_eig[out]
            w2, g2 = wo[:, 2], go[:, 2]
            lp = 0.5 * (w2 - np.sqrt(w2 * w2 + 4.0 * g2 * g2 + 1e-24))
            d2 = w2 - lp
            step_eig[out, 2] = -g2 / np.where(np.abs(d2) > 1e-12, d2, 1e-12)
            for m in (0, 1):
                wm, gm = wo[:, m], go[:, m]
                ln = 0.5 * (wm + np.sqrt(wm * wm + 4.0 * gm * gm + 1e-24))
                dm = wm - ln
                step_eig[out, m] = -gm / np.where(np.abs(dm) > 1e-12, dm, -1e-12)

        step = np.einsum("nij,nj->ni", v, step_eig)
        snorm = np.linalg.norm(step, axis=1)
        pts[r_idx] += step * np.minimum(1.0, max_step / np.maximum(snorm, 1e-15))[:, None]

    cand_idx = np.where(converged)[0]
    if len(cand_idx) == 0:
        return []
    cand_pts = pts[cand_idx]
    rho, grad, hess, lap, g_kin, v_pot, h_tot = eval_qtaim_batch(mol, m_occ, cand_pts)
    gnorm = np.linalg.norm(grad, axis=1)
    w, v = np.linalg.eigh(hess)
    valid = (gnorm < 1e-8) & (rho > 1e-6) & (w[:, 0] < -1e-9) & (w[:, 1] < -1e-9) & (w[:, 2] > 1e-9)

    bcps = []
    for k in np.where(valid)[0]:
        pos = cand_pts[k]
        if any(np.linalg.norm(pos - b["pos_bohr"]) < 0.05 for b in bcps):
            continue
        l1, l2, l3 = float(w[k, 0]), float(w[k, 1]), float(w[k, 2])
        gv, vv = float(g_kin[k]), float(v_pot[k])
        bcps.append({
            "pos_bohr": pos, "v3": v[k, :, 2].copy(),
            "rho_au": float(rho[k]), "lap_rho_au": float(lap[k]),
            "lambda1_au": l1, "lambda2_au": l2, "lambda3_au": l3,
            "ellipticity": float((l1 / l2) - 1.0),
            "G_au": gv, "V_au": vv, "H_au": float(h_tot[k]),
            "absV_over_G": float(abs(vv) / gv) if gv > 1e-15 else 0.0,
            "grad_norm_au": float(gnorm[k]),
        })
    return bcps


def trace_bond_path_single(mol, m_occ, atom_b, bcp_pos, v3_dir, sign, max_steps=600):
    """Adaptive RK4 ascent along +grad(rho) with strict overshoot halving for shifted H maxima."""
    r = bcp_pos + sign * 0.03 * v3_dir
    plen = 0.03
    rho_cur, g_cur = eval_rho_grad_batch(mol, m_occ, r[None, :])
    rho_val, g_vec = float(rho_cur[0]), g_cur[0]

    for _ in range(max_steps):
        dists = np.linalg.norm(atom_b - r[None, :], axis=1)
        imin, dmin = int(np.argmin(dists)), float(np.min(dists))
        if dmin < 0.18:
            return imin, plen + dmin
        gn = float(np.linalg.norm(g_vec))
        if gn < 1e-10:
            return (imin if dmin < 0.55 else None), plen + dmin

        h_step = 0.020 if dmin < 0.65 else 0.045
        accepted = False
        for _retry in range(12):
            k1 = g_vec / gn
            _, g2 = eval_rho_grad_batch(mol, m_occ, (r + 0.5 * h_step * k1)[None, :])
            gn2 = float(np.linalg.norm(g2[0])); k2 = g2[0] / gn2 if gn2 > 1e-14 else k1
            _, g3 = eval_rho_grad_batch(mol, m_occ, (r + 0.5 * h_step * k2)[None, :])
            gn3 = float(np.linalg.norm(g3[0])); k3 = g3[0] / gn3 if gn3 > 1e-14 else k2
            _, g4 = eval_rho_grad_batch(mol, m_occ, (r + h_step * k3)[None, :])
            gn4 = float(np.linalg.norm(g4[0])); k4 = g4[0] / gn4 if gn4 > 1e-14 else k3
            dr = (h_step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            r_new = r + dr
            rn, g_new = eval_rho_grad_batch(mol, m_occ, r_new[None, :])
            if float(rn[0]) > rho_val + 1e-14:
                plen += float(np.linalg.norm(dr))
                r, rho_val, g_vec = r_new, float(rn[0]), g_new[0]
                accepted = True
                break
            h_step *= 0.5
            if h_step < 1e-4:
                return (imin if dmin < 0.55 else None), plen + dmin
        if not accepted:
            return (imin if dmin < 0.55 else None), plen + dmin

    dists = np.linalg.norm(atom_b - r[None, :], axis=1)
    imin, dmin = int(np.argmin(dists)), float(np.min(dists))
    return (imin if dmin < 0.45 else None), plen + dmin


def classify_intermolecular_bcp(a_idx, b_idx, atoms, n_mon_a, idx_tip_a, idx_o_b, adj_a, ring_a, ring_b, labels_b):
    el_a, el_b = atoms[a_idx][0], atoms[b_idx][0]
    lbl_a = f"{el_a}{a_idx + 1}"
    b_loc = b_idx - n_mon_a
    lbl_b = labels_b[b_loc] if labels_b and b_loc < len(labels_b) else f"{el_b}{b_loc + 1}"

    tip_nb = set(adj_a.get(idx_tip_a, []))
    is_sub1 = (a_idx == idx_tip_a) or (a_idx in tip_nb and a_idx not in ring_a)
    sub2 = {nb for nb in tip_nb if nb not in ring_a}
    for nb in list(sub2):
        sub2.update(nb2 for nb2 in adj_a.get(nb, []) if nb2 not in ring_a)
    is_sub_grp = (a_idx == idx_tip_a) or (a_idx in sub2)

    b_imid = (b_idx in ring_b) or (lbl_b in HIS96_IMID_HEAVY)
    b_imid_h = lbl_b in HIS96_IMID_H

    if a_idx == idx_tip_a and b_idx == idx_o_b:
        c_class = "Axial_Tip_O"
    elif is_sub1 and b_idx == idx_o_b:
        c_class = "Substituent_CH_O" if el_a == "H" else f"Substituent_{el_a}_O"
    elif is_sub_grp and b_idx == idx_o_b:
        c_class = "Substituent_Group_O"
    elif (a_idx in ring_a) and b_imid:
        c_class = "Pi_Pi_Stacking"
    elif (el_a == "H" and b_imid) or ((a_idx in ring_a) and (el_b == "H" or b_imid_h)):
        c_class = "CH_Pi_Stacking"
    elif is_sub_grp:
        c_class = "Substituent_Imidazole" if (b_imid or b_imid_h) else "Substituent_Other"
    elif el_a == "H" and el_b == "O":
        c_class = "CH_O_Secondary"
    elif el_b == "H" and el_a == "O":
        c_class = "H_O_Secondary"
    else:
        c_class = "Other_Inter"
    return lbl_a, lbl_b, c_class


def write_gaussian_cube(path: Path, comment: str, atoms, origin_b, step_b, nxyz, vals_3d):
    nx, ny, nz = nxyz
    hdr = [
        comment,
        "PySCF 2.15.1 wB97X-D analytical NCI grid (atomic units: Bohr)",
        f"{len(atoms):5d} {origin_b[0]:12.6f} {origin_b[1]:12.6f} {origin_b[2]:12.6f}",
        f"{nx:5d} {step_b:12.6f} {0.0:12.6f} {0.0:12.6f}",
        f"{ny:5d} {0.0:12.6f} {step_b:12.6f} {0.0:12.6f}",
        f"{nz:5d} {0.0:12.6f} {0.0:12.6f} {step_b:12.6f}",
    ]
    for el, x, y, z in atoms:
        zn = ATOMIC_Z[el]
        hdr.append(f"{zn:5d} {float(zn):12.6f} {x * ANG_TO_BOHR:12.6f} {y * ANG_TO_BOHR:12.6f} {z * ANG_TO_BOHR:12.6f}")

    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write("\n".join(hdr) + "\n")
        for ix in range(nx):
            for iy in range(ny):
                row = vals_3d[ix, iy, :]
                for k in range(0, nz, 6):
                    fh.write(" ".join(f"{v:13.5E}" for v in row[k : k + 6]) + "\n")
    os.replace(tmp, path)


def generate_nci_cubes(mol, m_occ, atoms, n_mon_a, idx_tip_a, idx_o_b, inter_bcps, dimer_id, is_large):
    coords_a = np.array([[x, y, z] for _, x, y, z in atoms], dtype=np.float64)
    pa, pb = coords_a[:n_mon_a], coords_a[n_mon_a:]
    dmat = np.linalg.norm(pa[:, None, :] - pb[None, :, :], axis=-1)
    focus = [coords_a[idx_tip_a], coords_a[idx_o_b]]
    focus.extend(pa[i] for i in range(n_mon_a) if np.min(dmat[i, :]) <= 4.3)
    focus.extend(pb[j] for j in range(len(pb)) if np.min(dmat[:, j]) <= 4.3)
    focus.extend(np.array([b["bcp_x_A"], b["bcp_y_A"], b["bcp_z_A"]]) for b in inter_bcps)

    focus_b = np.array(focus, dtype=np.float64) * ANG_TO_BOHR
    pad_b = 1.6 * ANG_TO_BOHR
    step_b = 0.20 if is_large else 0.18
    origin = focus_b.min(axis=0) - pad_b
    box_max = focus_b.max(axis=0) + pad_b
    nxyz = tuple(int(np.ceil((box_max[d] - origin[d]) / step_b)) + 1 for d in range(3))
    nx, ny, nz = nxyz
    n_tot = nx * ny * nz

    gx, gy, gz = np.meshgrid(
        origin[0] + np.arange(nx) * step_b,
        origin[1] + np.arange(ny) * step_b,
        origin[2] + np.arange(nz) * step_b,
        indexing="ij",
    )
    grid_pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    rdg_flat = np.full(n_tot, 100.0, dtype=np.float64)
    sl2r_flat = np.zeros(n_tot, dtype=np.float64)

    for s0 in range(0, n_tot, 4096):
        s1 = min(s0 + 4096, n_tot)
        rho, grad, hess, _, _, _, _ = eval_qtaim_batch(mol, m_occ, grid_pts[s0:s1])
        gnorm = np.linalg.norm(grad, axis=1)
        m_nz = rho > 1e-10
        if np.any(m_nz):
            sl2r_flat[s0:s1][m_nz] = np.sign(np.linalg.eigvalsh(hess[m_nz])[:, 1]) * rho[m_nz]
        m_nci = (rho > 1e-6) & (rho <= 0.07)
        if np.any(m_nci):
            rdg_flat[s0:s1][m_nci] = np.minimum(RDG_PREFACTOR * gnorm[m_nci] / (rho[m_nci] ** (4.0 / 3.0)), 100.0)

    CUBE_DIR.mkdir(parents=True, exist_ok=True)
    rdg_p = CUBE_DIR / f"{dimer_id}_RDG.cube"
    sl2_p = CUBE_DIR / f"{dimer_id}_signLambda2Rho.cube"
    write_gaussian_cube(rdg_p, f"NCI RDG s(r) | {dimer_id}", atoms, origin, step_b, nxyz, rdg_flat.reshape(nxyz))
    write_gaussian_cube(sl2_p, f"NCI sign(lambda2)*rho [a.u.] | {dimer_id}", atoms, origin, step_b, nxyz, sl2r_flat.reshape(nxyz))
    return {"nxyz": list(nxyz), "n_grid_points": int(n_tot), "step_bohr": step_b}


def select_primary_bcp(inter_bcps, idx_tip_a, idx_o_b):
    if not inter_bcps:
        return None
    for cond in (
        lambda b: b["atom_A_idx"] == idx_tip_a and b["atom_B_idx"] == idx_o_b,
        lambda b: b["contact_class"].startswith("Substituent_") and b["atom_B_idx"] == idx_o_b,
        lambda b: b["contact_class"].startswith("Substituent_"),
    ):
        cand = [b for b in inter_bcps if cond(b)]
        if cand:
            return max(cand, key=lambda b: b["rho_au"])
    return max(inter_bcps, key=lambda b: b["rho_au"])


def run_single_worker(cfg_json: str):
    cfg = json.loads(cfg_json)
    threads, max_mem = int(cfg["threads"]), int(cfg["max_memory_mb"])
    scratch_dir = Path(cfg["scratch_dir"])
    scratch_dir.mkdir(parents=True, exist_ok=True)
    os.environ["PYSCF_TMPDIR"] = str(scratch_dir)
    os.environ["TMPDIR"] = str(scratch_dir)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = str(threads)

    from pyscf import dft, lib
    lib.param.TMPDIR = str(scratch_dir)
    lib.num_threads(threads)

    atoms, n_mon_a = cfg["atoms"], int(cfg["n_monA"])
    idx_tip_a, idx_o_b = int(cfg["idx_tip_A"]), int(cfg["idx_o_B"])
    dimer_id, labels_b = cfg["primary_id"], cfg.get("his96_labels")

    t0 = time.time()
    mf = None
    try:
        mol, auxmol, auxbasis, has_i, b_desc, a_desc = build_mol_and_aux(
            atoms, max_memory_mb=max_mem, log_path=cfg["out_log"], verbose=4
        )
        mf = dft.RKS(mol).density_fit(auxbasis=auxbasis)
        if has_i:
            mf = mf.sfx2c1e()
        mf.xc = XC_NAME
        mf.grids.level = GRIDS_LEVEL
        mf.conv_tol = SCF_CONV_TOL
        mf.max_cycle = SCF_MAX_CYCLE
        mf.max_memory = max_mem
        mf.with_df.max_memory = max_mem
        mf.with_df._cderi_to_save = str(scratch_dir / "cderi.h5")

        e_ha = float(mf.kernel())
        if not mf.converged:
            dm0 = mf.make_rdm1()
            mf_so = mf.newton(); mf_so.conv_tol = SCF_CONV_TOL
            e_ha = float(mf_so.kernel(dm0))
            if not mf_so.converged:
                raise RuntimeError(f"SCF failed to converge on {dimer_id}")
            mf = mf_so

        occ = mf.mo_occ > 1e-12
        mo_c = np.asarray(np.real_if_close(mf.mo_coeff[:, occ]), dtype=np.float64)
        m_occ = mo_c * np.sqrt(mf.mo_occ[occ])[None, :]
        if float(np.max(np.abs(m_occ @ m_occ.T - mf.make_rdm1()))) > 1e-10:
            raise RuntimeError("M_occ density matrix factorization mismatch")
        try:
            mf.with_df.reset()
        except Exception:
            pass
        t_scf = time.time() - t0

        t1 = time.time()
        seeds = generate_intermolecular_seeds(atoms, n_mon_a, idx_tip_a, idx_o_b)
        raw_bcps = search_bcps_vectorized(mol, m_occ, seeds)
        atom_b = mol.atom_coords(unit="Bohr")
        adj_a = build_bond_graph(atoms[:n_mon_a])
        ring_a = find_ring_atoms(atoms, range(0, n_mon_a), 6)
        ring_b = find_ring_atoms(atoms, range(n_mon_a, len(atoms)), 5)

        inter_bcps = []
        for b in raw_bcps:
            a1, l1 = trace_bond_path_single(mol, m_occ, atom_b, b["pos_bohr"], b["v3"], +1.0)
            a2, l2 = trace_bond_path_single(mol, m_occ, atom_b, b["pos_bohr"], b["v3"], -1.0)
            if a1 is None or a2 is None or ((a1 < n_mon_a) == (a2 < n_mon_a)):
                continue
            a_idx, b_idx = (a1, a2) if a1 < n_mon_a else (a2, a1)
            lbl_a, lbl_b, c_cls = classify_intermolecular_bcp(
                a_idx, b_idx, atoms, n_mon_a, idx_tip_a, idx_o_b, adj_a, ring_a, ring_b, labels_b
            )
            bp_a = float((l1 + l2) * BOHR_TO_ANG)
            d_ab = float(np.linalg.norm(atom_b[a_idx] - atom_b[b_idx]) * BOHR_TO_ANG)
            pos_a = b["pos_bohr"] * BOHR_TO_ANG
            inter_bcps.append({
                "atom_A_idx": int(a_idx), "atom_A_elem": atoms[a_idx][0], "atom_A_label": lbl_a,
                "atom_B_idx": int(b_idx), "atom_B_elem": atoms[b_idx][0], "atom_B_label": lbl_b,
                "pair_label": f"{lbl_a}--{lbl_b}", "contact_class": c_cls,
                "dist_AB_A": round(d_ab, 4), "bond_path_A": round(bp_a, 4),
                "bp_curvature_ratio": round(bp_a / max(d_ab, 1e-6), 4),
                "rho_au": b["rho_au"], "lap_rho_au": b["lap_rho_au"],
                "lambda1_au": b["lambda1_au"], "lambda2_au": b["lambda2_au"], "lambda3_au": b["lambda3_au"],
                "ellipticity": b["ellipticity"], "G_au": b["G_au"], "V_au": b["V_au"],
                "H_au": b["H_au"], "absV_over_G": b["absV_over_G"], "grad_norm_au": b["grad_norm_au"],
                "bcp_x_A": round(float(pos_a[0]), 5), "bcp_y_A": round(float(pos_a[1]), 5), "bcp_z_A": round(float(pos_a[2]), 5),
            })
        inter_bcps.sort(key=lambda x: x["rho_au"], reverse=True)
        t_qtaim = time.time() - t1

        nci_meta, t_nci = None, 0.0
        if cfg["do_nci"]:
            t2 = time.time()
            nci_meta = generate_nci_cubes(mol, m_occ, atoms, n_mon_a, idx_tip_a, idx_o_b, inter_bcps, dimer_id, cfg["is_large"])
            t_nci = time.time() - t2

        atomic_write_json(Path(cfg["json_out"]), {
            "primary_id": dimer_id, "method_version": METHOD_VERSION,
            "basis_desc": b_desc, "aux_desc": a_desc, "is_all_electron_x2c": bool(has_i),
            "n_atoms": len(atoms), "nelec_dimer": int(mol.nelectron), "ecp_count": int(len(mol._ecpbas)),
            "nao_dimer": int(mol.nao), "naux_dimer": int(auxmol.nao), "E_dimer_elec_Ha": e_ha,
            "n_seeds": int(len(seeds)), "n_inter_bcps": int(len(inter_bcps)),
            "primary_bcp": select_primary_bcp(inter_bcps, idx_tip_a, idx_o_b),
            "inter_bcps": inter_bcps, "nci_meta": nci_meta,
            "elapsed_scf_sec": round(t_scf, 2), "elapsed_qtaim_sec": round(t_qtaim, 2),
            "elapsed_nci_sec": round(t_nci, 2), "elapsed_total_sec": round(time.time() - t0, 2),
        })
    finally:
        if mf is not None:
            try:
                mf.with_df.reset()
            except Exception:
                pass
        del mf
        gc.collect()


def execute_dimer_task(task, threads, max_mem, scratch_root, scratch_tag, use_idle=False):
    cache_file = CACHE_DIR / f"{task['geom_hash']}.json"
    nci_ok = (not task["do_nci"]) or (
        (CUBE_DIR / f"{task['primary_id']}_RDG.cube").exists()
        and (CUBE_DIR / f"{task['primary_id']}_signLambda2Rho.cube").exists()
    )
    if cache_file.exists() and nci_ok:
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        if data.get("method_version") == METHOD_VERSION:
            return task, data, True

    scratch_dir = scratch_root / f"w_{task['primary_id']}_{os.getpid()}"
    scratch_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "primary_id": task["primary_id"], "atoms": task["atoms"], "n_monA": task["n_monA"],
        "idx_tip_A": task["idx_tip_A"], "idx_o_B": task["idx_o_B"],
        "his96_labels": task.get("his96_labels"), "do_nci": task["do_nci"],
        "is_large": task["series"] == "Full_His96", "threads": threads,
        "max_memory_mb": max_mem, "scratch_dir": str(scratch_dir),
        "out_log": str(LOG_DIR / f"{task['primary_id']}.log"), "json_out": str(cache_file),
    }
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", json.dumps(cfg)]
    if use_idle and shutil.which("ionice"):
        cmd = ["ionice", "-c", "3"] + cmd
    env = os.environ.copy()
    env["PYSCF_TMPDIR"] = str(scratch_dir)
    env["TMPDIR"] = str(scratch_dir)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[var] = str(threads)

    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    shutil.rmtree(scratch_dir, ignore_errors=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Block 4 worker failed on {task['primary_id']} ({scratch_tag}):\n"
            f"STDOUT:\n{proc.stdout[-1200:]}\nSTDERR:\n{proc.stderr[-4000:]}"
        )
    return task, json.loads(cache_file.read_text(encoding="utf-8")), False


def build_42_key_dimers():
    manifest = json.loads((BASE_DIR / "dimer_manifest.json").read_text(encoding="utf-8"))
    by_id = {r["dimer_id"]: r for r in manifest}
    opt180 = json.loads((BASE_DIR / "results_block2_sapt0" / "optimal_180_dimers.json").read_text(encoding="utf-8"))
    selected = [dict(r) for r in manifest if r["series"] in ("NMA_Main", "Trp23_Leu54", "Full_His96")]
    for info in opt180.values():
        src = dict(by_id[info["dimer_id"]])
        src["series"] = "NMA_Main"; src["regime"] = "Ideal_180_Opt"
        selected.append(src)
    return selected


def main():
    t_start = time.time()
    i_sh = load_iodine_x2c_basis()
    print(f"[PRE-CHECK] All-electron '{IODINE_X2C_BASIS}' on I loaded OK ({len(i_sh)} shells).", flush=True)
    for d in (OUT_DIR, CACHE_DIR, LOG_DIR, CUBE_DIR, RAM_SCRATCH_ROOT):
        d.mkdir(parents=True, exist_ok=True)

    selected = build_42_key_dimers()
    unique_tasks = {}
    for rec in selected:
        atoms = read_xyz(BASE_DIR / rec["xyz_file"])
        sig = json.dumps({"m": METHOD_VERSION, "a": atoms, "na": rec["n_monA"], "ta": rec["idx_tip_A"], "ob": rec["idx_o_B"]}, sort_keys=True)
        gh = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:16]
        rec["geom_hash"] = gh
        h_lbl = rec.get("his96_labels") or (DEFAULT_HIS96_LABELS if rec["series"] == "Full_His96" and rec["n_monB"] == 29 else None)
        if gh not in unique_tasks:
            nao, naux, est_b = estimate_2x_cderi_bytes(atoms)
            unique_tasks[gh] = {
                "geom_hash": gh, "primary_id": rec["dimer_id"], "series": rec["series"],
                "atoms": atoms, "n_monA": rec["n_monA"], "idx_tip_A": rec["idx_tip_A"],
                "idx_o_B": rec["idx_o_B"], "his96_labels": h_lbl, "do_nci": rec["dimer_id"] in NCI_TARGETS,
                "nao": nao, "naux": naux, "est_gb": est_b / (1024 ** 3),
            }
        elif rec["dimer_id"] in NCI_TARGETS:
            unique_tasks[gh]["do_nci"] = True
            unique_tasks[gh]["primary_id"] = rec["dimer_id"]

    phase_a = [t for t in unique_tasks.values() if t["series"] != "Full_His96" and t["est_gb"] <= 6.2]
    phase_b = [t for t in unique_tasks.values() if t["series"] == "Full_His96" or t["est_gb"] > 6.2]
    n_tot = len(phase_a) + len(phase_b)
    shm_free = shutil.disk_usage("/dev/shm").free / (1024 ** 3)
    print(f"=== BLOCK 4: PySCF Analytical QTAIM + 3D NCI ({len(selected)} dimers -> {n_tot} unique, {sum(t['do_nci'] for t in unique_tasks.values())} NCI) ===", flush=True)
    print(f"  Phase A: {len(phase_a)} dimers (2x4t, /dev/shm; free={shm_free:.1f} GiB) | Phase B: {len(phase_b)} heavy dimers (1x8t, [MEM-GUARD])", flush=True)

    results_by_hash, done_cnt = {}, 0
    def log_prog(t, res, cached, loc=""):
        nonlocal done_cnt
        done_cnt += 1
        ts = "CACHE " if cached else f"{res['elapsed_total_sec']:5.1f}s"
        ae = "X2C-AE" if res["is_all_electron_x2c"] else "TZVPD "
        nc = "+NCI" if res.get("nci_meta") else "    "
        p = res.get("primary_bcp")
        s_rho = sum(b["rho_au"] for b in res["inter_bcps"])
        info = (
            f"{p['pair_label']:14s} [{p['contact_class']:16s}] rho={p['rho_au']:.4f} "
            f"lap={p['lap_rho_au']:+.4f} |V|/G={p['absV_over_G']:.3f} |g|={p['grad_norm_au']:.1e} "
            f"(N={res['n_inter_bcps']:2d}, sum_rho={s_rho:.4f})"
        ) if p else "NO_INTER_BCP"
        print(f"  [{done_cnt:02d}/{n_tot}] {t['primary_id']:24s} ({ts} {ae}{nc}) | {info}{' ['+loc+']' if loc else ''}", flush=True)

    pool = ThreadPoolExecutor(max_workers=2)
    try:
        futs = [pool.submit(execute_dimer_task, t, 4, 5500, RAM_SCRATCH_ROOT, "RAM:/dev/shm", False) for t in phase_a]
        for fut in as_completed(futs):
            t, res, cached = fut.result()
            results_by_hash[t["geom_hash"]] = res
            log_prog(t, res, cached)
    except Exception:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)

    for t in phase_b:
        cf = CACHE_DIR / f"{t['geom_hash']}.json"
        nci_ok = (not t["do_nci"]) or ((CUBE_DIR / f"{t['primary_id']}_RDG.cube").exists() and (CUBE_DIR / f"{t['primary_id']}_signLambda2Rho.cube").exists())
        if cf.exists() and nci_ok:
            data = json.loads(cf.read_text(encoding="utf-8"))
            if data.get("method_version") == METHOD_VERSION:
                results_by_hash[t["geom_hash"]] = data
                log_prog(t, data, True)
                continue

        est_gb, nao, naux = t["est_gb"], t["nao"], t["naux"]
        free_gb = shutil.disk_usage("/dev/shm").free / (1024 ** 3)
        if est_gb <= free_gb - 1.5:
            s_root, s_tag, idle = RAM_SCRATCH_ROOT, f"RAM {est_gb:.1f}/{free_gb:.1f}G", False
        else:
            DISK_SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
            s_root, s_tag, idle = DISK_SCRATCH_ROOT, f"MEM-GUARD->ionice {est_gb:.1f}G", True
            print(f"  [MEM-GUARD] {t['primary_id']}: nao={nao}, naux={naux}, est 2x_cderi={est_gb:.1f} GiB > usable /dev/shm ({free_gb-1.5:.1f} GiB) -> ionice -c 3", flush=True)
        t, res, cached = execute_dimer_task(t, 8, 12000, s_root, s_tag, idle)
        results_by_hash[t["geom_hash"]] = res
        log_prog(t, res, cached, loc=s_tag)

    shutil.rmtree(RAM_SCRATCH_ROOT, ignore_errors=True)
    shutil.rmtree(DISK_SCRATCH_ROOT, ignore_errors=True)

    all_bcps_rows, sum_rows, max_grad, max_ecp = [], [], 0.0, 0
    for rec in selected:
        res = results_by_hash[rec["geom_hash"]]
        max_ecp = max(max_ecp, int(res["ecp_count"]))
        ibcps, p = res["inter_bcps"], res["primary_bcp"]
        for rk, b in enumerate(ibcps, 1):
            max_grad = max(max_grad, float(b["grad_norm_au"]))
            is_p = (p is not None) and (b["atom_A_idx"] == p["atom_A_idx"] and b["atom_B_idx"] == p["atom_B_idx"] and abs(b["rho_au"] - p["rho_au"]) < 1e-12)
            all_bcps_rows.append({
                "dimer_id": rec["dimer_id"], "series": rec["series"], "substituent": rec["substituent"], "regime": rec["regime"],
                "bcp_rank": rk, "is_primary_contact": is_p, "atom_A_idx": b["atom_A_idx"], "atom_A_label": b["atom_A_label"],
                "atom_B_idx": b["atom_B_idx"], "atom_B_label": b["atom_B_label"], "pair_label": b["pair_label"],
                "contact_class": b["contact_class"], "dist_AB_A": b["dist_AB_A"], "bond_path_A": b["bond_path_A"],
                "bp_curvature_ratio": b["bp_curvature_ratio"], "rho_au": round(b["rho_au"], 6), "lap_rho_au": round(b["lap_rho_au"], 6),
                "lambda1_au": round(b["lambda1_au"], 6), "lambda2_au": round(b["lambda2_au"], 6), "lambda3_au": round(b["lambda3_au"], 6),
                "ellipticity": round(b["ellipticity"], 4), "G_au": round(b["G_au"], 6), "V_au": round(b["V_au"], 6),
                "H_au": round(b["H_au"], 6), "absV_over_G": round(b["absV_over_G"], 4), "grad_norm_au": float(f"{b['grad_norm_au']:.3e}"),
                "bcp_x_A": b["bcp_x_A"], "bcp_y_A": b["bcp_y_A"], "bcp_z_A": b["bcp_z_A"],
            })
        sub_b = [b for b in ibcps if b["contact_class"].startswith(("Axial_", "Substituent_"))]
        stk_b = [b for b in ibcps if b["contact_class"] in ("Pi_Pi_Stacking", "CH_Pi_Stacking")]
        top = ibcps[0] if ibcps else None
        sum_rows.append({
            "dimer_id": rec["dimer_id"], "series": rec["series"], "substituent": rec["substituent"], "regime": rec["regime"],
            "d_axis_A": rec["d_axis_A"], "theta1_deg": rec["theta1_deg"], "theta2_deg": rec["theta2_deg"], "min_inter_A": rec["min_inter_A"],
            "basis_desc": res["basis_desc"], "is_all_electron_x2c": res["is_all_electron_x2c"], "nelec_dimer": res["nelec_dimer"],
            "ecp_count": res["ecp_count"], "E_dimer_elec_Ha": round(res["E_dimer_elec_Ha"], 8),
            "axial_tip_O_bcp_found": any(b["contact_class"] == "Axial_Tip_O" for b in ibcps),
            "primary_pair": p["pair_label"] if p else "NONE", "primary_class": p["contact_class"] if p else "NONE",
            "primary_dist_AB_A": p["dist_AB_A"] if p else np.nan, "primary_bond_path_A": p["bond_path_A"] if p else np.nan,
            "primary_bp_curvature": p["bp_curvature_ratio"] if p else np.nan,
            "rho_BCP_au": round(p["rho_au"], 6) if p else np.nan, "lap_rho_BCP_au": round(p["lap_rho_au"], 6) if p else np.nan,
            "lambda1_au": round(p["lambda1_au"], 6) if p else np.nan, "lambda2_au": round(p["lambda2_au"], 6) if p else np.nan,
            "lambda3_au": round(p["lambda3_au"], 6) if p else np.nan, "ellipticity": round(p["ellipticity"], 4) if p else np.nan,
            "G_BCP_au": round(p["G_au"], 6) if p else np.nan, "V_BCP_au": round(p["V_au"], 6) if p else np.nan,
            "H_BCP_au": round(p["H_au"], 6) if p else np.nan, "absV_over_G": round(p["absV_over_G"], 4) if p else np.nan,
            "grad_norm_au": float(f"{p['grad_norm_au']:.3e}") if p else np.nan,
            "n_inter_bcps": len(ibcps), "sum_rho_inter_au": round(sum(b["rho_au"] for b in ibcps), 6),
            "sum_lap_inter_au": round(sum(b["lap_rho_au"] for b in ibcps), 6), "sum_G_inter_au": round(sum(b["G_au"] for b in ibcps), 6),
            "sum_V_inter_au": round(sum(b["V_au"] for b in ibcps), 6), "sum_H_inter_au": round(sum(b["H_au"] for b in ibcps), 6),
            "n_sub_bcps": len(sub_b), "sum_rho_sub_au": round(sum(b["rho_au"] for b in sub_b), 6),
            "n_stacking_bcps": len(stk_b), "sum_rho_stacking_au": round(sum(b["rho_au"] for b in stk_b), 6),
            "strongest_inter_pair": top["pair_label"] if top else "NONE", "strongest_inter_class": top["contact_class"] if top else "NONE",
            "strongest_inter_rho_au": round(top["rho_au"], 6) if top else np.nan,
            "nci_cubes_generated": bool(res.get("nci_meta") is not None and rec["dimer_id"] in NCI_TARGETS),
        })

    df_bcps, df_sum = pd.DataFrame(all_bcps_rows), pd.DataFrame(sum_rows)
    df_bcps.to_csv(OUT_DIR / "QTAIM_All_Intermolecular_BCPs.csv", index=False)
    df_sum.to_csv(OUT_DIR / "QTAIM_Main_Summary_42Dimers.csv", index=False)

    b3_csv = BASE_DIR / "results_block3_dft_bsse" / "Merged_SAPT0_vs_DFT_BSSE_42Dimers.csv"
    merged_ok, max_de_non_i = False, None
    if b3_csv.exists():
        df_b3 = pd.read_csv(b3_csv)
        cols_b3 = ["dimer_id", "regime", "E_AB_elec_Ha", "DFT_CP_kcal", "BSSE_kcal", "SAPT0_Total_kcal", "SAPT0_Elst_kcal", "SAPT0_Exch_kcal", "SAPT0_Ind_kcal", "SAPT0_Disp_kcal"]
        df_m = df_sum.merge(df_b3[cols_b3], on=["dimer_id", "regime"], how="left")
        non_i = df_m[~df_m["is_all_electron_x2c"]]
        if len(non_i) > 0:
            max_de_non_i = float(np.max(np.abs(non_i["E_dimer_elec_Ha"] - non_i["E_AB_elec_Ha"])))
        df_m.to_csv(OUT_DIR / "Merged_SAPT0_DFT_QTAIM_42Dimers.csv", index=False)
        merged_ok = True

    stats = {
        "method_version": METHOD_VERSION, "n_dimers": len(df_sum), "n_unique_geometries": n_tot,
        "n_iodine_all_electron_x2c": int(df_sum["is_all_electron_x2c"].sum()),
        "max_ecp_count_across_all_42": max_ecp, "total_intermolecular_bcps_found": len(df_bcps),
        "max_grad_norm_au_all_bcps": float(f"{max_grad:.3e}"), "all_grad_norms_below_1e8": bool(max_grad < 1e-8),
        "max_abs_dE_vs_Block3_non_iodine_Ha": max_de_non_i,
        "nci_cubes_count": int(df_sum["nci_cubes_generated"].sum()), "elapsed_minutes": round((time.time() - t_start) / 60.0, 2),
    }
    atomic_write_json(OUT_DIR / "qtaim_summary_stats.json", stats)

    zip_path = BASE_DIR / "Block4_QTAIM_Results.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in ("QTAIM_Main_Summary_42Dimers.csv", "QTAIM_All_Intermolecular_BCPs.csv", "qtaim_summary_stats.json"):
            zf.write(OUT_DIR / fn, arcname=fn)
        if merged_ok:
            zf.write(OUT_DIR / "Merged_SAPT0_DFT_QTAIM_42Dimers.csv", arcname="Merged_SAPT0_DFT_QTAIM_42Dimers.csv")

    de_str = f"{max_de_non_i:.2e} Ha" if max_de_non_i is not None else "N/A"
    print(f"\n=== BLOCK 4 COMPLETE IN {(time.time() - t_start) / 60.0:.1f} MIN ===", flush=True)
    print(f"  Audit: max_ecp={max_ecp} | inter_BCPs={len(df_bcps)} | max|grad rho|={max_grad:.2e} | max|dE_vs_B3|={de_str} | NCI={stats['nci_cubes_count']}/11", flush=True)
    cols = ["dimer_id", "regime", "primary_pair", "primary_class", "rho_BCP_au", "lap_rho_BCP_au", "H_BCP_au", "absV_over_G", "n_inter_bcps", "sum_rho_inter_au"]
    print(df_sum[cols].to_string(index=False))
    print(f"\nTables archive: {zip_path}\nNCI .cube dir : {CUBE_DIR}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        run_single_worker(sys.argv[2])
    else:
        main()
