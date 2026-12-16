#!/usr/bin/env python3
"""
Block 7B: MACE-OMOL (wB97M-V/def2-TZVPD, float64) Evaluation Across 1,377 MD Equilibrium Frames
- Evaluates BOTH matched contacts per frame (reusing isolated mon_A energy):
    1) dE_FullHis96_kcal = E(A + Full_His96) - E(A) - E(Full_His96)
    2) dE_NMA_kcal       = E(A + NMA)        - E(A) - E(NMA)
    3) dE_StackFlank_kcal = dE_FullHis96_kcal - dE_NMA_kcal
- Checkpoints each trajectory atomically to results_block7_md_mlip/traj_cache/{traj_id}.csv.
"""
import os
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import gc
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from ase import Atoms
from mace.calculators import mace_omol

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

EV_TO_KCAL = 23.06054783061903
BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "results_block7_md_mlip"
EXT_DIR = OUT_DIR / "extracted"
CACHE_DIR = OUT_DIR / "traj_cache"


def eval_energy_kcal(calc, symbols: list[str], positions: np.ndarray) -> float:
    at = Atoms(symbols=symbols, positions=positions, pbc=False)
    at.info["charge"] = 0
    at.info["mult"] = 1
    at.info["spin"] = 1
    at.calc = calc
    return float(at.get_potential_energy()) * EV_TO_KCAL


def main():
    t_all = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df_geom = pd.read_csv(OUT_DIR / "MD_Extracted_Geometry_1377Frames.csv")
    traj_ids = list(dict.fromkeys(df_geom["traj_id"].tolist()))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    print(f"=== BLOCK 7B: MACE-OMOL (float64) ON {len(df_geom)} MD FRAMES ({len(traj_ids)} TRAJS) ===", flush=True)
    print(f"  Device: {device} ({gpu_name})", flush=True)

    calc = None
    all_parts = []
    done_now = 0
    todo_total = sum(1 for tid in traj_ids if not (CACHE_DIR / f"{tid}.csv").exists())
    t_compute_start = None

    for idx, tid in enumerate(traj_ids, 1):
        cache_csv = CACHE_DIR / f"{tid}.csv"
        if cache_csv.exists():
            part = pd.read_csv(cache_csv)
            if len(part) == 51:
                all_parts.append(part)
                print(f"  [{idx:02d}/{len(traj_ids)}] {tid:12s} [CACHED] | FullHis96={part['dE_FullHis96_kcal'].mean():+6.2f}, NMA={part['dE_NMA_kcal'].mean():+6.2f}", flush=True)
                continue

        if calc is None:
            t_ld = time.time()
            calc = mace_omol(device=device, default_dtype="float64")
            print(f"  [LOAD] MACE-OMOL loaded on {device.upper()} in {time.time() - t_ld:.1f}s", flush=True)
            t_compute_start = time.time()

        t_tr = time.time()
        npz = np.load(EXT_DIR / f"{tid}.npz", allow_pickle=False)
        frame_idxs = npz["frame_idxs"]
        el_a = [str(x) for x in npz["elems_a"].tolist()]
        el_his = [str(x) for x in npz["elems_his"].tolist()]
        el_nma = [str(x) for x in npz["elems_nma"].tolist()]
        el_ahis = el_a + el_his
        el_anma = el_a + el_nma

        c_a = npz["coords_a"]
        c_his = npz["coords_his"]
        c_nma = npz["coords_nma"]

        rows = []
        for k in range(len(frame_idxs)):
            pa, ph, pn = c_a[k], c_his[k], c_nma[k]
            e_a = eval_energy_kcal(calc, el_a, pa)
            e_his = eval_energy_kcal(calc, el_his, ph)
            e_ahis = eval_energy_kcal(calc, el_ahis, np.vstack([pa, ph]))
            e_nma = eval_energy_kcal(calc, el_nma, pn)
            e_anma = eval_energy_kcal(calc, el_anma, np.vstack([pa, pn]))

            de_his = e_ahis - e_a - e_his
            de_nma = e_anma - e_a - e_nma
            rows.append({
                "traj_id": tid,
                "frame_idx": int(frame_idxs[k]),
                "dE_FullHis96_kcal": round(de_his, 4),
                "dE_NMA_kcal": round(de_nma, 4),
                "dE_StackFlank_kcal": round(de_his - de_nma, 4),
            })

        part = pd.DataFrame(rows)
        tmp_csv = cache_csv.with_suffix(f".tmp.{os.getpid()}")
        part.to_csv(tmp_csv, index=False)
        os.replace(tmp_csv, cache_csv)
        all_parts.append(part)

        done_now += 1
        avg_tr = (time.time() - t_compute_start) / done_now
        eta_min = avg_tr * (todo_total - done_now) / 60.0
        print(
            f"  [{idx:02d}/{len(traj_ids)}] {tid:12s} ({time.time()-t_tr:4.1f}s, ETA {eta_min:4.1f}m) | "
            f"FullHis96={part['dE_FullHis96_kcal'].mean():+6.2f}±{part['dE_FullHis96_kcal'].std():.2f} | "
            f"NMA={part['dE_NMA_kcal'].mean():+6.2f}±{part['dE_NMA_kcal'].std():.2f} | "
            f"Stack={part['dE_StackFlank_kcal'].mean():+6.2f}",
            flush=True,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df_e = pd.concat(all_parts, ignore_index=True)
    df_merged = df_geom.merge(df_e, on=["traj_id", "frame_idx"], how="left")
    if df_merged["dE_FullHis96_kcal"].isna().any():
        raise RuntimeError("Missing MACE-OMOL values after merge!")
    df_merged.to_csv(OUT_DIR / "MD_MACE_OMOL_All_1377Frames.csv", index=False)

    if calc is not None:
        del calc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\n=== BLOCK 7B COMPLETE IN {(time.time() - t_all)/60.0:.1f} min -> MD_MACE_OMOL_All_1377Frames.csv ===", flush=True)


if __name__ == "__main__":
    main()
