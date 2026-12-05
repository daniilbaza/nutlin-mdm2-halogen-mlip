#!/usr/bin/env python3
"""
Block 2: Canonical SAPT0 / def2-SVPD Energy Decomposition across all 95 dimers.
- Uses Psi4 canonical sapt0 (DF-SCF / DF-SAPT) with 100% uniform settings across every system.
- Phase A (NMA-sized dimers): 2 concurrent workers x 4 threads, scratch in RAM (/dev/shm).
- Phase B (Full_His96 dimers, 44-52 atoms): 1 worker x 8 threads; uses /dev/shm for <=19 GB
  dimers (4-H..4-CN) and ionice-throttled local scratch (deleted immediately per dimer) for
  the 3 largest systems (4-OCH3, 4-CF3, 2,4-DiOMe, 21-27 GB peak scratch).
- Deduplicates identical geometries by SHA-256 hash and resumes seamlessly from cache.
"""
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

KCAL_PER_HA = 627.5094740631
KB_KCAL = 0.001987204259
TEMP_K = 300.0

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "results_block2_sapt0"
CACHE_DIR = OUT_DIR / "cache"
LOG_DIR = OUT_DIR / "logs"
RAM_ROOT = Path("/dev/shm/psi4_nutlin_block2")
DISK_SCRATCH_ROOT = BASE_DIR / "scratch_large_his96"

DISK_SCRATCH_IDS = {
    "FullHis96_4OCH3_4HG7",
    "FullHis96_4CF3_4HG7",
    "FullHis96_24DiOMe_4HG7",
}


def run_single_worker(cfg_json):
    import psi4

    cfg = json.loads(cfg_json)
    scratch = Path(cfg["scratch_dir"])
    scratch.mkdir(parents=True, exist_ok=True)
    os.environ["PSI_SCRATCH"] = str(scratch)
    psi4.core.IOManager.shared_object().set_default_path(str(scratch))
    psi4.set_num_threads(int(cfg["threads"]))
    psi4.set_memory(cfg["memory"])
    psi4.core.set_output_file(cfg["out_log"], False)

    t0 = time.time()
    try:
        mol = psi4.geometry(cfg["geom_str"])
        psi4.set_options({
            "basis": "def2-svpd",
            "df_basis_scf": "def2-universal-jkfit",
            "df_basis_sapt": "def2-tzvpp-ri",
            "scf_type": "df",
            "freeze_core": False,
        })
        psi4.energy("sapt0", molecule=mol)
        res = {
            "SAPT0_Total_kcal": float(psi4.variable("SAPT0 TOTAL ENERGY")) * KCAL_PER_HA,
            "SAPT0_Elst_kcal": float(psi4.variable("SAPT0 ELST ENERGY")) * KCAL_PER_HA,
            "SAPT0_Exch_kcal": float(psi4.variable("SAPT0 EXCH ENERGY")) * KCAL_PER_HA,
            "SAPT0_Ind_kcal": float(psi4.variable("SAPT0 IND ENERGY")) * KCAL_PER_HA,
            "SAPT0_Disp_kcal": float(psi4.variable("SAPT0 DISP ENERGY")) * KCAL_PER_HA,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        Path(cfg["json_out"]).write_text(json.dumps(res, indent=2), encoding="utf-8")
    finally:
        psi4.core.clean()
        shutil.rmtree(scratch, ignore_errors=True)


def build_psi4_geom_from_xyz(xyz_path, n_mon_a):
    lines = Path(xyz_path).read_text(encoding="utf-8").splitlines()
    atom_lines = [ln.strip() for ln in lines[2:] if ln.strip()]
    mon_a = atom_lines[:n_mon_a]
    mon_b = atom_lines[n_mon_a:]
    geom = ["0 1"] + [f"  {ln}" for ln in mon_a] + ["--", "0 1"] + [f"  {ln}" for ln in mon_b]
    geom.append("units angstrom\nno_reorient\nno_com\nsymmetry c1")
    return "\n".join(geom)


def execute_task(task, threads, memory, scratch_root, use_idle_io=False):
    cache_file = CACHE_DIR / f"{task['geom_hash']}.json"
    if cache_file.exists():
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        return task, data, True

    scratch_dir = scratch_root / f"w_{task['primary_id']}_{os.getpid()}"
    cfg = {
        "geom_str": task["geom_str"],
        "threads": threads,
        "memory": memory,
        "scratch_dir": str(scratch_dir),
        "out_log": str(LOG_DIR / f"{task['primary_id']}.log"),
        "json_out": str(cache_file),
    }
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", json.dumps(cfg)]
    if use_idle_io and shutil.which("ionice"):
        cmd = ["ionice", "-c", "3"] + cmd

    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    shutil.rmtree(scratch_dir, ignore_errors=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"SAPT0 failed on {task['primary_id']}:\nSTDOUT:\n{proc.stdout[-600:]}\nSTDERR:\n{proc.stderr[-1000:]}"
        )
    data = json.loads(cache_file.read_text(encoding="utf-8"))
    return task, data, False


def main():
    t_start = time.time()
    for d in (OUT_DIR, CACHE_DIR, LOG_DIR, RAM_ROOT, DISK_SCRATCH_ROOT):
        d.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((BASE_DIR / "dimer_manifest.json").read_text(encoding="utf-8"))

    unique_tasks = {}
    for rec in manifest:
        geom_str = build_psi4_geom_from_xyz(BASE_DIR / rec["xyz_file"], rec["n_monA"])
        g_hash = hashlib.sha256(geom_str.encode("utf-8")).hexdigest()[:16]
        rec["geom_hash"] = g_hash
        if g_hash not in unique_tasks:
            unique_tasks[g_hash] = {
                "geom_hash": g_hash,
                "primary_id": rec["dimer_id"],
                "series": rec["series"],
                "geom_str": geom_str,
            }

    small_tasks = [t for t in unique_tasks.values() if t["series"] != "Full_His96"]
    large_tasks = [t for t in unique_tasks.values() if t["series"] == "Full_His96"]
    n_tot = len(small_tasks) + len(large_tasks)

    print(
        f"=== BLOCK 2: Canonical SAPT0 / def2-SVPD ({len(manifest)} dimers -> {n_tot} unique geometries) ===",
        flush=True,
    )
    print(f"  Phase A: {len(small_tasks)} NMA-size dimers (2 workers x 4 threads, /dev/shm)", flush=True)
    print(f"  Phase B: {len(large_tasks)} Full_His96 dimers (1 worker x 8 threads; RAM <=19 GB, disk+ionice for OCH3/CF3/24DiOMe)", flush=True)

    results_by_hash = {}
    done_cnt = 0

    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(execute_task, t, 4, "4 GB", RAM_ROOT, False) for t in small_tasks]
        for fut in as_completed(futs):
            t, res, cached = fut.result()
            results_by_hash[t["geom_hash"]] = res
            done_cnt += 1
            tag = "CACHE" if cached else f"{res['elapsed_sec']:5.1f}s"
            print(
                f"  [{done_cnt:02d}/{n_tot}] {t['primary_id']:26s} ({tag}) | "
                f"Tot={res['SAPT0_Total_kcal']:+6.2f} (Elst={res['SAPT0_Elst_kcal']:+6.2f}, "
                f"Exch={res['SAPT0_Exch_kcal']:+6.2f}, Ind={res['SAPT0_Ind_kcal']:+6.2f}, "
                f"Disp={res['SAPT0_Disp_kcal']:+6.2f})",
                flush=True,
            )

    for t in large_tasks:
        use_disk = t["primary_id"] in DISK_SCRATCH_IDS
        s_root = DISK_SCRATCH_ROOT if use_disk else RAM_ROOT
        mem_s = "6 GB" if use_disk else "4 GB"
        if not (CACHE_DIR / f"{t['geom_hash']}.json").exists():
            loc_lbl = "DISK (ionice -c 3)" if use_disk else "RAM (/dev/shm)"
            print(f"  [START ] {t['primary_id']} -> scratch={loc_lbl}...", flush=True)
        t, res, cached = execute_task(t, 8, mem_s, s_root, use_disk)
        results_by_hash[t["geom_hash"]] = res
        done_cnt += 1
        tag = "CACHE" if cached else f"{res['elapsed_sec']:5.1f}s"
        print(
            f"  [{done_cnt:02d}/{n_tot}] {t['primary_id']:26s} ({tag}) | "
            f"Tot={res['SAPT0_Total_kcal']:+6.2f} (Elst={res['SAPT0_Elst_kcal']:+6.2f}, "
            f"Exch={res['SAPT0_Exch_kcal']:+6.2f}, Ind={res['SAPT0_Ind_kcal']:+6.2f}, "
            f"Disp={res['SAPT0_Disp_kcal']:+6.2f})",
            flush=True,
        )

    shutil.rmtree(RAM_ROOT, ignore_errors=True)
    shutil.rmtree(DISK_SCRATCH_ROOT, ignore_errors=True)

    all_rows = []
    for rec in manifest:
        res = results_by_hash[rec["geom_hash"]]
        row = {
            "dimer_id": rec["dimer_id"],
            "series": rec["series"],
            "substituent": rec["substituent"],
            "regime": rec["regime"],
            "d_axis_A": rec["d_axis_A"],
            "theta1_deg": rec["theta1_deg"],
            "theta2_deg": rec["theta2_deg"],
            "min_inter_A": rec["min_inter_A"],
            "vdw_factor": rec.get("vdw_factor", np.nan),
            "phi_deg": rec.get("phi_deg", np.nan),
            "SAPT0_Total_kcal": round(res["SAPT0_Total_kcal"], 3),
            "SAPT0_Elst_kcal": round(res["SAPT0_Elst_kcal"], 3),
            "SAPT0_Exch_kcal": round(res["SAPT0_Exch_kcal"], 3),
            "SAPT0_Ind_kcal": round(res["SAPT0_Ind_kcal"], 3),
            "SAPT0_Disp_kcal": round(res["SAPT0_Disp_kcal"], 3),
        }
        all_rows.append(row)

    df_all = pd.DataFrame(all_rows)
    df_all.to_csv(OUT_DIR / "SAPT0_All_Dimers.csv", index=False)

    df_scan = df_all[df_all["series"] == "NMA_Scan180"].copy()
    opt_180_map = {}
    opt_rows = []
    for sub, grp in df_scan.groupby("substituent", sort=False):
        best_row = grp.loc[grp["SAPT0_Total_kcal"].idxmin()].to_dict()
        opt_180_map[sub] = {
            "dimer_id": best_row["dimer_id"],
            "d_opt_A": float(best_row["d_axis_A"]),
            "vdw_factor": float(best_row["vdw_factor"]),
            "SAPT0_Total_kcal": float(best_row["SAPT0_Total_kcal"]),
        }
        best_row["regime"] = "Ideal_180_Opt"
        best_row["series"] = "NMA_Main"
        opt_rows.append(best_row)

    (OUT_DIR / "optimal_180_dimers.json").write_text(json.dumps(opt_180_map, indent=2), encoding="utf-8")

    df_main = pd.concat(
        [
            df_all[df_all["series"].isin(["NMA_Main", "Trp23_Leu54", "Full_His96"])],
            pd.DataFrame(opt_rows),
        ],
        ignore_index=True,
    )
    df_main.to_csv(OUT_DIR / "SAPT0_Main_Comparison_Table.csv", index=False)

    df_rot = df_all[df_all["series"] == "Rotor_4CH3"].sort_values("phi_deg").copy()
    e_rot = df_rot["SAPT0_Total_kcal"].values
    w_b = np.exp(-(e_rot - e_rot.min()) / (KB_KCAL * TEMP_K))
    w_b /= w_b.sum()
    df_rot["Boltzmann_Weight_300K"] = np.round(w_b, 4)
    df_rot.to_csv(OUT_DIR / "SAPT0_4CH3_Rotor300K.csv", index=False)
    boltz_mean = float(np.dot(w_b, e_rot))

    zip_path = BASE_DIR / "Block2_SAPT0_Results.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in (
            "SAPT0_All_Dimers.csv",
            "SAPT0_Main_Comparison_Table.csv",
            "SAPT0_4CH3_Rotor300K.csv",
            "optimal_180_dimers.json",
        ):
            zf.write(OUT_DIR / fn, arcname=fn)

    print(f"\n=== BLOCK 2 COMPLETE IN {(time.time() - t_start) / 60.0:.1f} MIN ===", flush=True)
    print(f"4-CH3 Methyl Rotor 300 K Boltzmann <SAPT0> = {boltz_mean:+.3f} kcal/mol "
          f"(range {e_rot.min():+.3f} .. {e_rot.max():+.3f})", flush=True)
    print("\n--- Key Summary (NMA_Main + Ideal_180_Opt + Trp23 + Full_His96) ---")
    cols_show = [
        "substituent", "regime", "d_axis_A", "theta1_deg",
        "SAPT0_Total_kcal", "SAPT0_Elst_kcal", "SAPT0_Exch_kcal", "SAPT0_Ind_kcal", "SAPT0_Disp_kcal",
    ]
    print(df_main[cols_show].to_string(index=False))
    print(f"\nArchive ready for upload: {zip_path}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        run_single_worker(sys.argv[2])
    else:
        main()
