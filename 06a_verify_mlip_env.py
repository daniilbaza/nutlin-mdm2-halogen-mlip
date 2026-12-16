#!/usr/bin/env python3
"""
Block 6A: Clean MLIP Backend Loader & SO(3) Smoke-Test on Iodine (Z=53)
Models (evaluated sequentially to respect 6 GiB VRAM on RTX 3050):
  1. AIMNet2      (wB97M-D3 + long-range electrostatics; 4-member ensemble if exposed)
  2. MACE_OFF23_M (wB97M-D3(BJ), local equivariant, cutoff 5.0 A, float64)
  3. MACE_OFF23_L (wB97M-D3(BJ), local equivariant, cutoff 5.0 A, float64)
  4. MACE_OMOL    (OMol25 wB97M-V/def2-TZVPD with VV10 dispersion, float64)
"""
import os
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import gc
import inspect
import json
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from ase import Atoms

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

EV_TO_KCAL = 23.06054783061903
BASE_DIR = Path(__file__).resolve().parent

MODEL_SPECS = [
    {"name": "AIMNet2",      "kind": "aimnet2",  "arg": "aimnet2", "dtype": "float32", "so3_tol_kcal": 5e-3},
    {"name": "MACE_OFF23_M", "kind": "mace_off", "arg": "medium",  "dtype": "float64", "so3_tol_kcal": 1e-5},
    {"name": "MACE_OFF23_L", "kind": "mace_off", "arg": "large",   "dtype": "float64", "so3_tol_kcal": 1e-5},
    {"name": "MACE_OMOL",    "kind": "mace_omol","arg": None,      "dtype": "float64", "so3_tol_kcal": 1e-5},
]


def read_xyz(path: Path):
    lines = [l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    n = int(lines[0])
    return [[sp[0], float(sp[1]), float(sp[2]), float(sp[3])] for sp in (l.split() for l in lines[2 : 2 + n])]


def atoms_from_list(atom_list) -> Atoms:
    symbols = [a[0] for a in atom_list]
    positions = np.array([[a[1], a[2], a[3]] for a in atom_list], dtype=np.float64)
    at = Atoms(symbols=symbols, positions=positions, pbc=False)
    at.info["charge"] = 0
    at.info["mult"] = 1
    at.info["spin"] = 1
    return at


def transform_atoms_so3(atom_list):
    """Apply deterministic nontrivial SO(3) rotation + translation."""
    a, b, g = np.radians([37.3, 61.8, 118.5])
    rz1 = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    rz2 = np.array([[np.cos(g), -np.sin(g), 0], [np.sin(g), np.cos(g), 0], [0, 0, 1]])
    rot = rz2 @ ry @ rz1
    shift = np.array([13.7, -8.4, 5.2], dtype=np.float64)
    out = []
    for el, x, y, z in atom_list:
        p = rot @ np.array([x, y, z], dtype=np.float64) + shift
        out.append([el, float(p[0]), float(p[1]), float(p[2])])
    return out


def _detect_aimnet_member_names():
    """Check if aimnet registry exposes individual 4-member wB97M-D3 checkpoints."""
    for mod_path in ("aimnet.calculators.model_registry", "aimnet.calculators"):
        try:
            mod = __import__(mod_path, fromlist=["*"])
            for attr in ("MODEL_REGISTRY", "MODELS", "aliases", "model_registry"):
                reg = getattr(mod, attr, None)
                if isinstance(reg, dict):
                    for prefix in ("aimnet2_wb97m_", "aimnet2_wb97m_d3_", "aimnet2_"):
                        cands = [f"{prefix}{i}" for i in range(4)]
                        if all(c in reg for c in cands):
                            return cands
        except Exception:
            continue
    return None


def _make_aimnet_runner(device: str):
    from aimnet.calculators import AIMNet2ASE, AIMNet2Calculator

    sig_calc = inspect.signature(AIMNet2Calculator.__init__)
    sig_ase = inspect.signature(AIMNet2ASE.__init__)
    ase_kw = {}
    if "charge" in sig_ase.parameters:
        ase_kw["charge"] = 0
    if "mult" in sig_ase.parameters:
        ase_kw["mult"] = 1

    def build_one(model_id: str, dev: str):
        kw = {"device": dev} if "device" in sig_calc.parameters else {}
        return AIMNet2Calculator(model_id, **kw)

    member_names = _detect_aimnet_member_names()
    calcs = []
    if member_names:
        try:
            calcs = [build_one(mn, device) for mn in member_names]
            desc = f"aimnet2 4-member ensemble ({member_names[0]}..{member_names[-1]})"
        except Exception:
            calcs = []

    if not calcs:
        base = build_one("aimnet2", device)
        calcs = [base]
        n_sub = len(getattr(getattr(base, "model", None), "models", []))
        desc = f"aimnet2 canonical ({'built-in ' + str(n_sub) + '-ens' if n_sub > 1 else 'default checkpoint'})"

    def eval_kcal(atom_list) -> dict:
        vals = []
        for bc in calcs:
            at = atoms_from_list(atom_list)
            at.calc = AIMNet2ASE(bc, **ase_kw)
            vals.append(float(at.get_potential_energy()) * EV_TO_KCAL)
        return {"mean": float(np.mean(vals)), "members": vals if len(vals) > 1 else None}

    return {"eval": eval_kcal, "calcs": calcs, "device": device, "desc": desc}


def _make_mace_runner(kind: str, arg, device: str):
    from mace.calculators import mace_off, mace_omol

    if kind == "mace_off":
        calc = mace_off(model=arg, device=device, default_dtype="float64")
        desc = f"mace_off({arg}, float64)"
    else:
        kw = {"device": device, "default_dtype": "float64"}
        if arg is not None:
            kw["model"] = arg
        calc = mace_omol(**kw)
        desc = "mace_omol(default, wB97M-V/OMol25, float64)"

    def eval_kcal(atom_list) -> dict:
        at = atoms_from_list(atom_list)
        at.calc = calc
        val = float(at.get_potential_energy()) * EV_TO_KCAL
        return {"mean": val, "members": None}

    return {"eval": eval_kcal, "calcs": [calc], "device": device, "desc": desc}


def load_single_model(spec: dict, prefer_device: str = None):
    dev = prefer_device or ("cuda" if torch.cuda.is_available() else "cpu")
    for try_dev in ([dev, "cpu"] if dev == "cuda" else ["cpu"]):
        try:
            if spec["kind"] == "aimnet2":
                runner = _make_aimnet_runner(try_dev)
            else:
                runner = _make_mace_runner(spec["kind"], spec["arg"], try_dev)
            return runner
        except torch.cuda.OutOfMemoryError:
            print(f"  [VRAM-GUARD] {spec['name']} hit CUDA OOM on load -> falling back to CPU", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
        except Exception:
            if try_dev == "cpu":
                raise
            print(f"  [WARN] {spec['name']} failed on CUDA -> retrying on CPU", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    raise RuntimeError(f"Could not load {spec['name']}")


def eval_with_oom_guard(spec: dict, runner: dict, atom_list) -> tuple[dict, dict]:
    try:
        return runner["eval"](atom_list), runner
    except torch.cuda.OutOfMemoryError:
        print(f"  [VRAM-GUARD] {spec['name']} hit CUDA OOM during eval -> switching model to CPU", flush=True)
        release_model(runner)
        runner = load_single_model(spec, prefer_device="cpu")
        return runner["eval"](atom_list), runner


def release_model(runner: dict):
    if runner is None:
        return
    runner.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def interaction_from_entries(e_ab: dict, e_a: dict, e_b: dict) -> tuple[float, float]:
    """Compute interaction energy mean and exact per-member ensemble std (if available)."""
    if e_ab.get("members") and e_a.get("members") and e_b.get("members"):
        de_k = [ab - a - b for ab, a, b in zip(e_ab["members"], e_a["members"], e_b["members"])]
        return float(np.mean(de_k)), float(np.std(de_k, ddof=1)) if len(de_k) > 1 else np.nan
    return float(e_ab["mean"] - e_a["mean"] - e_b["mean"]), np.nan


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if dev == "cuda" else "CPU-only"
    print("=== BLOCK 6A: SEQUENTIAL MLIP LOADER & SO(3) SMOKE-TEST ===", flush=True)
    print(f"  PyTorch={torch.__version__} | Device={dev} ({gpu_name})", flush=True)

    manifest = json.loads((BASE_DIR / "dimer_manifest.json").read_text(encoding="utf-8"))
    rec_4i = next(r for r in manifest if r["dimer_id"] == "NMA_4I_Pocket_MD")
    atoms = read_xyz(BASE_DIR / rec_4i["xyz_file"])
    n_a = int(rec_4i["n_monA"])
    mon_a, mon_b = atoms[:n_a], atoms[n_a:]

    atoms_r = transform_atoms_so3(atoms)
    mon_a_r, mon_b_r = atoms_r[:n_a], atoms_r[n_a:]

    print(f"\n  Target: {rec_4i['dimer_id']} (natm={len(atoms)}, Iodine Z=53)", flush=True)
    print(f"  Ref Block 3 DFT-CP (wB97X-D/def2-TZVPD) : -0.216 kcal/mol", flush=True)
    print(f"  Ref Block 2 SAPT0  (def2-SVPD)          : -0.167 kcal/mol\n", flush=True)

    passed = 0
    for spec in MODEL_SPECS:
        t0 = time.time()
        try:
            runner = load_single_model(spec, prefer_device=dev)
        except Exception as e:
            print(f"  [SKIP] {spec['name']:13s} failed to load ({e})", flush=True)
            continue

        e_ab, runner = eval_with_oom_guard(spec, runner, atoms)
        e_a, runner = eval_with_oom_guard(spec, runner, mon_a)
        e_b, runner = eval_with_oom_guard(spec, runner, mon_b)
        de_orig, de_std = interaction_from_entries(e_ab, e_a, e_b)

        e_ab_r, runner = eval_with_oom_guard(spec, runner, atoms_r)
        e_a_r, runner = eval_with_oom_guard(spec, runner, mon_a_r)
        e_b_r, runner = eval_with_oom_guard(spec, runner, mon_b_r)
        de_rot, _ = interaction_from_entries(e_ab_r, e_a_r, e_b_r)

        so3_drift = abs(de_orig - de_rot)
        std_str = f" ± {de_std:.3f}" if not np.isnan(de_std) else ""
        print(
            f"  [{runner['device'].upper():4s}] {spec['name']:13s} | dE = {de_orig:+7.3f}{std_str} kcal/mol "
            f"(err vs DFT-CP: {de_orig - (-0.216):+6.3f}) | SO(3) drift = {so3_drift:.2e} | "
            f"{time.time() - t0:4.1f}s | {runner['desc']}",
            flush=True,
        )
        release_model(runner)
        if so3_drift > spec["so3_tol_kcal"]:
            raise RuntimeError(f"SO(3) invariance failed for {spec['name']}: drift={so3_drift:.3e} kcal/mol")
        passed += 1

    if passed == 0:
        raise RuntimeError("No MLIP models loaded successfully!")
    print(f"\n[OK] Block 6A passed ({passed}/{len(MODEL_SPECS)} models verified)! Ready for 06b_run_mlip_energies.py.", flush=True)


if __name__ == "__main__":
    main()
