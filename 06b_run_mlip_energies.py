#!/usr/bin/env python3
"""
Block 6B: Complete MLIP Benchmark Across Blocks 2, 3, 4, 5A, and 5B
- Evaluates each MLIP sequentially (VRAM-safe on RTX 3050 6 GiB) over all unique
  geometries across:
    * All 95 supramolecular dimers (dimer_manifest.json -> Blocks 2, 3, 4)
    * All 12 micro-hydration complexes Ar-X...H2O + 10 optimized monomers (Block 5B):
      computes vertical dE_int, monomer deformation E_def, and adiabatic dE_bind.
    * All 8 relaxed torsion scan geometries of 4-OCH3 (Block 5A).
- Tags Paper #1 clean scope (9 mono-substituted 4-X probes + C6F5I_Ref, excluding 2,4-DiOMe)
  and deduplicates the identical 4-Cl 3.008 A geometry (N_unique_Paper1 = 40).
"""
import hashlib
import importlib.util
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "results_block6_mlip"
CACHE_FILE = OUT_DIR / "cache" / "mlip_sp_cache_v2.json"
METHOD_VERSION = "Block6_MLIP_v2_SO3_Block5Bind_OMOL"

_spec = importlib.util.spec_from_file_location("b6a", BASE_DIR / "06a_verify_mlip_env.py")
b6a = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b6a)


def geom_hash(atom_list) -> str:
    rounded = [[a[0], round(float(a[1]), 6), round(float(a[2]), 6), round(float(a[3]), 6)] for a in atom_list]
    payload = json.dumps({"v": METHOD_VERSION, "atoms": rounded}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def load_cache() -> dict:
    if CACHE_FILE.exists():
        try:
            data = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
            if data.get("method_version") == METHOD_VERSION:
                return data.get("records", {})
        except Exception:
            pass
    return {}


def save_cache(records: dict):
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = CACHE_FILE.with_suffix(f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps({"method_version": METHOD_VERSION, "records": records}, indent=2), encoding="utf-8")
    os.replace(tmp, CACHE_FILE)


def register_geom(pool: dict, atom_list) -> str:
    gh = geom_hash(atom_list)
    if gh not in pool:
        pool[gh] = atom_list
    return gh


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== BLOCK 6B: FULL MLIP EVALUATION (BLOCKS 2-5) ===", flush=True)

    geom_pool = {}

    # 1. Register all 95 dimers (AB, A, B)
    manifest = json.loads((BASE_DIR / "dimer_manifest.json").read_text(encoding="utf-8"))
    dimer_refs = []
    for rec in manifest:
        atoms = b6a.read_xyz(BASE_DIR / rec["xyz_file"])
        n_a = int(rec["n_monA"])
        h_ab = register_geom(geom_pool, atoms)
        h_a = register_geom(geom_pool, atoms[:n_a])
        h_b = register_geom(geom_pool, atoms[n_a:])
        dimer_refs.append({"dimer_id": rec["dimer_id"], "h_ab": h_ab, "h_a": h_a, "h_b": h_b})

    # 2. Register Block 5B (12 water complexes + 10 optimized isolated monomers)
    b5_dir = BASE_DIR / "results_block5_methoxy_water"
    b5b_csv = b5_dir / "Block5B_Hydration_Main_Summary.csv"
    b5b_refs = []
    if b5b_csv.exists():
        df_b5b_ref = pd.read_csv(b5b_csv)
        w_dir = b5_dir / "structures_5b_water"
        h_h2o_opt = register_geom(geom_pool, b6a.read_xyz(w_dir / "opt_monomer_H2O.xyz"))
        for _, row in df_b5b_ref.iterrows():
            cid = str(row["complex_id"])
            sub = str(row["substituent"])
            safe = sub.replace(",", "").replace("-", "")
            cpx_atoms = b6a.read_xyz(w_dir / f"{cid}_opt.xyz")
            if [a[0] for a in cpx_atoms[-3:]] != ["O", "H", "H"]:
                raise RuntimeError(f"Expected H2O as last 3 atoms in {cid}_opt.xyz")
            mono_atoms = b6a.read_xyz(w_dir / f"opt_monomer_{safe}.xyz")
            b5b_refs.append({
                "complex_id": cid,
                "h_ab": register_geom(geom_pool, cpx_atoms),
                "h_ar_cpx": register_geom(geom_pool, cpx_atoms[:-3]),
                "h_w_cpx": register_geom(geom_pool, cpx_atoms[-3:]),
                "h_ar_opt": register_geom(geom_pool, mono_atoms),
                "h_w_opt": h_h2o_opt,
            })

    # 3. Register Block 5A (8 torsion scan points of 4-OCH3)
    b5a_csv = b5_dir / "Block5A_Torsion_Scans_Raw.csv"
    b5a_refs = []
    if b5a_csv.exists():
        df_b5a_ref = pd.read_csv(b5a_csv)
        s_dir = b5_dir / "structures_5a_scans"
        for _, row in df_b5a_ref.iterrows():
            sid = str(row["scan_id"])
            phi = int(row["phi_target_deg"])
            xp = s_dir / f"{sid}_phi{phi:03d}.xyz"
            b5a_refs.append({"scan_id": sid, "phi_target_deg": phi, "h": register_geom(geom_pool, b6a.read_xyz(xp))})

    print(
        f"  Collected {len(geom_pool)} unique geometries "
        f"(95 dimers + {len(b5b_refs)} Block-5B complexes + {len(b5a_refs)} Block-5A points)",
        flush=True,
    )

    cache = load_cache()
    active_models = []
    model_meta = {}

    for spec in b6a.MODEL_SPECS:
        mname = spec["name"]
        missing = [gh for gh in geom_pool if mname not in cache.get(gh, {})]
        if not missing:
            active_models.append(mname)
            model_meta[mname] = {"status": "cached"}
            print(f"  [CACHE ] {mname:13s} : all {len(geom_pool)} geometries already cached", flush=True)
            continue

        tm = time.time()
        try:
            runner = b6a.load_single_model(spec)
        except Exception as e:
            print(f"  [SKIP  ] {mname:13s} failed to load ({e})", flush=True)
            continue

        print(f"  [RUN   ] {mname:13s} on {runner['device'].upper()} ({len(missing)}/{len(geom_pool)} geoms) | {runner['desc']}", flush=True)
        for i, gh in enumerate(missing, 1):
            res, runner = b6a.eval_with_oom_guard(spec, runner, geom_pool[gh])
            cache.setdefault(gh, {})[mname] = res
            if i % 60 == 0 or i == len(missing):
                print(f"    -> {mname:13s} [{i:3d}/{len(missing):3d}] elapsed={time.time() - tm:5.1f}s", flush=True)

        save_cache(cache)
        model_meta[mname] = {"device": runner["device"], "desc": runner["desc"], "elapsed_sec": round(time.time() - tm, 2)}
        b6a.release_model(runner)
        active_models.append(mname)

    if not active_models:
        raise RuntimeError("No MLIP models evaluated!")

    # ---- Build 95-dimer table ----
    dimer_rows = []
    for dr in dimer_refs:
        row = {"dimer_id": dr["dimer_id"], "geom_hash": dr["h_ab"]}
        for m in active_models:
            de, de_std = b6a.interaction_from_entries(cache[dr["h_ab"]][m], cache[dr["h_a"]][m], cache[dr["h_b"]][m])
            row[f"{m}_kcal"] = round(de, 4)
            if not np.isnan(de_std):
                row[f"{m}_ens_std_kcal"] = round(de_std, 4)
        dimer_rows.append(row)
    df_ml = pd.DataFrame(dimer_rows)

    df_95 = pd.read_csv(BASE_DIR / "results_block2_sapt0" / "SAPT0_All_Dimers.csv").merge(df_ml, on="dimer_id", how="left")
    df_95.to_csv(OUT_DIR / "MLIP_All_95Dimers.csv", index=False)

    # ---- Build 42-dimer benchmark table with clean Paper #1 & uniqueness flags ----
    df_42 = pd.read_csv(BASE_DIR / "results_block3_dft_bsse" / "Merged_SAPT0_vs_DFT_BSSE_42Dimers.csv").merge(df_ml, on="dimer_id", how="left")
    df_42["is_paper1"] = ~df_42["substituent"].astype(str).str.contains("2,4-DiOMe|24DiOMe", case=False, regex=True)
    df_42["is_unique_geom"] = ~df_42.duplicated(subset=["geom_hash"], keep="first")
    for m in active_models:
        df_42[f"Err_{m}_vs_DFTCP_kcal"] = np.round(df_42[f"{m}_kcal"] - df_42["DFT_CP_kcal"], 4)

    n_p1_uniq = int((df_42["is_paper1"] & df_42["is_unique_geom"]).sum())
    if n_p1_uniq != 40:
        raise RuntimeError(f"Paper #1 unique dimer invariant failed: expected 40, got {n_p1_uniq}")
    df_42.to_csv(OUT_DIR / "Merged_42Dimers_SAPT0_DFTCP_MLIP.csv", index=False)

    b4_csv = BASE_DIR / "results_block4_qtaim_nci" / "Merged_SAPT0_DFT_QTAIM_42Dimers.csv"
    if b4_csv.exists():
        df_b4 = pd.read_csv(b4_csv).merge(df_ml, on="dimer_id", how="left")
        df_b4["is_paper1"] = ~df_b4["substituent"].astype(str).str.contains("2,4-DiOMe|24DiOMe", case=False, regex=True)
        df_b4["is_unique_geom"] = ~df_b4.duplicated(subset=["geom_hash"], keep="first")
        df_b4.to_csv(OUT_DIR / "Master_42Dimers_SAPT0_DFTCP_QTAIM_MLIP.csv", index=False)

    # ---- Build Block 5B Hydration Table (vertical Int + E_def + adiabatic Bind) ----
    if b5b_refs:
        w_rows = []
        max_id_err = 0.0
        for wr in b5b_refs:
            row = {"complex_id": wr["complex_id"]}
            for m in active_models:
                de_int, de_int_std = b6a.interaction_from_entries(cache[wr["h_ab"]][m], cache[wr["h_ar_cpx"]][m], cache[wr["h_w_cpx"]][m])
                de_bind, de_bind_std = b6a.interaction_from_entries(cache[wr["h_ab"]][m], cache[wr["h_ar_opt"]][m], cache[wr["h_w_opt"]][m])
                e_def_ar = cache[wr["h_ar_cpx"]][m]["mean"] - cache[wr["h_ar_opt"]][m]["mean"]
                e_def_w = cache[wr["h_w_cpx"]][m]["mean"] - cache[wr["h_w_opt"]][m]["mean"]
                e_def_tot = e_def_ar + e_def_w
                max_id_err = max(max_id_err, abs((de_int + e_def_tot) - de_bind))
                row[f"{m}_Int_kcal"] = round(de_int, 4)
                row[f"{m}_Edef_kcal"] = round(e_def_tot, 4)
                row[f"{m}_Bind_kcal"] = round(de_bind, 4)
                if not np.isnan(de_bind_std):
                    row[f"{m}_Bind_ens_std_kcal"] = round(de_bind_std, 4)
            w_rows.append(row)
        if max_id_err > 1e-3:
            raise RuntimeError(f"Block 5B thermodynamic identity |Int + Edef - Bind| failed: {max_id_err:.3e}")
        df_5b_ml = pd.read_csv(b5b_csv).merge(pd.DataFrame(w_rows), on="complex_id", how="left")
        for m in active_models:
            df_5b_ml[f"Err_{m}_Int_kcal"] = np.round(df_5b_ml[f"{m}_Int_kcal"] - df_5b_ml["DFT_Int_CP_kcal"], 4)
            df_5b_ml[f"Err_{m}_Bind_kcal"] = np.round(df_5b_ml[f"{m}_Bind_kcal"] - df_5b_ml["DFT_Bind_CP_kcal"], 4)
        df_5b_ml.to_csv(OUT_DIR / "MLIP_Block5B_Hydration_12Complexes.csv", index=False)
        print(f"  [BLOCK 5B] Verified |Int + Edef - Bind| max_err = {max_id_err:.2e} kcal/mol -> MLIP_Block5B_Hydration_12Complexes.csv", flush=True)

    # ---- Build Block 5A Torsion Scan Table (4-OCH3, 8 points) ----
    if b5a_refs:
        df_5a_ml = pd.read_csv(b5a_csv).copy()
        for m in active_models:
            vals = [cache[r["h"]][m]["mean"] for r in b5a_refs]
            e0 = vals[0]
            emin = min(vals)
            df_5a_ml[f"{m}_dE_vs_0deg_kcal"] = [round(v - e0, 4) for v in vals]
            df_5a_ml[f"{m}_dE_vs_min_kcal"] = [round(v - emin, 4) for v in vals]
            df_5a_ml[f"Err_{m}_vs_DFT_kcal"] = np.round(df_5a_ml[f"{m}_dE_vs_0deg_kcal"] - df_5a_ml["dE_vs_0deg_kcal"], 4)
        df_5a_ml.to_csv(OUT_DIR / "MLIP_Block5A_Torsion_4OCH3.csv", index=False)
        print("  [BLOCK 5A] Evaluated 8 torsion scan points -> MLIP_Block5A_Torsion_4OCH3.csv", flush=True)

    (OUT_DIR / "mlip_run_metadata.json").write_text(
        json.dumps({"method_version": METHOD_VERSION, "active_models": active_models, "models": model_meta, "n_paper1_unique": n_p1_uniq}, indent=2),
        encoding="utf-8",
    )
    print(f"\n=== BLOCK 6B COMPLETE IN {time.time() - t0:.1f}s | Active models: {active_models} ===", flush=True)


if __name__ == "__main__":
    main()
