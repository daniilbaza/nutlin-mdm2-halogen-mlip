#!/usr/bin/env python3
"""
Block 6C: Complete Statistical & Physical Audit + 2x2 Publication Figure (600 DPI)
- Clean Paper #1 scope (N=40 unique dimers; 2,4-DiOMe isolated to archival rows).
- Separates Pocket_MD (7) vs Trp23_Leu54 (3, cutoff test at 4.9-5.2 A) vs Pauli wall (Exch > 5).
- Splits angular frustration into true isodistant sigma-hole probes (4-F..4-I, 4-CN; d(min_inter)=0)
  and bulky C3v steric controls (4-CH3, 4-CF3; d(min_inter)>0.58 A).
- Audits 180-deg scans without fake d_opt on repulsive 4-F/4-CN, comparing bound well depth to DFT-CP.
- Audits C6F5I charge-transfer ref, 4-CH3 300K rotor, Block 5B hydration (Int & Bind), Block 5A torsion.
"""
import json
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "results_block6_mlip"
RT_300K = 1.98720425864083e-3 * 300.0


def calc_metrics(y_ref: np.ndarray, y_pred: np.ndarray) -> dict:
    diff = y_pred - y_ref
    adiff = np.abs(diff)
    r = float(stats.pearsonr(y_ref, y_pred)[0]) if len(y_ref) >= 3 else np.nan
    rho = float(stats.spearmanr(y_ref, y_pred)[0]) if len(y_ref) >= 3 else np.nan
    slope, intercept = np.polyfit(y_ref, y_pred, 1) if len(y_ref) >= 2 else (np.nan, np.nan)
    return {
        "N": int(len(y_ref)),
        "Pearson_r": round(r, 4),
        "Spearman_rho": round(rho, 4),
        "Slope": round(float(slope), 3),
        "Intercept": round(float(intercept), 3),
        "MAE_kcal": round(float(np.mean(adiff)), 3),
        "MedAE_kcal": round(float(np.median(adiff)), 3),
        "RMSE_kcal": round(float(np.sqrt(np.mean(diff ** 2))), 3),
        "MSE_bias_kcal": round(float(np.mean(diff)), 3),
        "MaxAE_kcal": round(float(np.max(adiff)), 3),
    }


def detect_models(df: pd.DataFrame) -> list[str]:
    meta_p = OUT_DIR / "mlip_run_metadata.json"
    if meta_p.exists():
        return json.loads(meta_p.read_text(encoding="utf-8"))["active_models"]
    return [c[:-5] for c in df.columns if c.endswith("_kcal") and c.startswith(("AIMNet2", "MACE_")) and "ens_std" not in c]


def fit_parabolic_min(d_arr: np.ndarray, e_arr: np.ndarray) -> tuple[float, float, str]:
    idx = int(np.argmin(e_arr))
    e_min = float(e_arr[idx])
    if e_min >= 0.0:
        return np.nan, e_min, "Repulsive_NoWell"
    if idx == 0:
        return float(d_arr[0]), e_min, "LeftBoundary_Min"
    if idx == len(d_arr) - 1:
        return float(d_arr[-1]), e_min, "RightBoundary_Min"
    x = d_arr[idx - 1 : idx + 2]
    y = e_arr[idx - 1 : idx + 2]
    a, b, c = np.polyfit(x, y, 2)
    if a > 1e-9:
        d_p = float(-b / (2.0 * a))
        e_p = float(a * d_p ** 2 + b * d_p + c)
        if x[0] <= d_p <= x[2]:
            return round(d_p, 4), round(e_p, 4), "Interior_BoundWell"
    return float(d_arr[idx]), e_min, "Interior_GridMin"


def main():
    df42 = pd.read_csv(OUT_DIR / "Merged_42Dimers_SAPT0_DFTCP_MLIP.csv")
    df95 = pd.read_csv(OUT_DIR / "MLIP_All_95Dimers.csv")
    models = detect_models(df42)

    df_p1 = df42[df42["is_paper1"] & df42["is_unique_geom"]].copy()
    assert len(df_p1) == 40, f"Expected 40 unique Paper #1 dimers, got {len(df_p1)}"

    df5b_p = OUT_DIR / "MLIP_Block5B_Hydration_12Complexes.csv"
    df5a_p = OUT_DIR / "MLIP_Block5A_Torsion_4OCH3.csv"
    df5b = pd.read_csv(df5b_p) if df5b_p.exists() else None
    df5a = pd.read_csv(df5a_p) if df5a_p.exists() else None

    # ---- 1. Subset metrics (Paper #1 clean + dedicated regimes + Block 5B + archival) ----
    subsets = [
        ("Paper1_Unique_40",         df_p1, "DFT_CP_kcal", "SAPT0_Total_kcal", ""),
        ("Pocket_MD (7)",            df42[df42["regime"] == "Pocket_MD"], "DFT_CP_kcal", "SAPT0_Total_kcal", ""),
        ("Trp23_Leu54_Cutoff (3)",   df42[df42["regime"] == "Trp23_MD"], "DFT_CP_kcal", "SAPT0_Total_kcal", ""),
        ("IsoDist_180 (7)",          df42[df42["regime"] == "IsoDist_180"], "DFT_CP_kcal", "SAPT0_Total_kcal", ""),
        ("NormVdW_092_180 (7)",      df42[df42["regime"] == "NormVdW_092_180"], "DFT_CP_kcal", "SAPT0_Total_kcal", ""),
        ("Ideal_180_Opt (7)",        df42[df42["regime"] == "Ideal_180_Opt"], "DFT_CP_kcal", "SAPT0_Total_kcal", ""),
        ("NMA_Main_Unique (28)",     df_p1[df_p1["series"] == "NMA_Main"], "DFT_CP_kcal", "SAPT0_Total_kcal", ""),
        ("Full_His96_Paper1 (9)",    df_p1[df_p1["series"] == "Full_His96"], "DFT_CP_kcal", "SAPT0_Total_kcal", ""),
        ("Pauli_Wall_Exch_gt5",      df_p1[df_p1["SAPT0_Exch_kcal"] > 5.0], "DFT_CP_kcal", "SAPT0_Total_kcal", ""),
        ("Archive_All_42_Raw",       df42, "DFT_CP_kcal", "SAPT0_Total_kcal", ""),
        ("Archive_Full_His96_10",    df42[df42["series"] == "Full_His96"], "DFT_CP_kcal", "SAPT0_Total_kcal", ""),
    ]
    if df5b is not None:
        subsets.append(("Block5B_Hydration_Int (12)",  df5b, "DFT_Int_CP_kcal",  "SAPT0_Total_kcal", "_Int"))
        subsets.append(("Block5B_Hydration_Bind (12)", df5b, "DFT_Bind_CP_kcal", None,               "_Bind"))

    sub_rows = []
    for sub_name, sdf, ref_col, sapt_col, suf in subsets:
        y_ref = sdf[ref_col].to_numpy()
        if sapt_col is not None:
            sub_rows.append({"Subset": sub_name, "Ref": ref_col, "Method": "SAPT0_def2SVPD", **calc_metrics(y_ref, sdf[sapt_col].to_numpy())})
        for m in models:
            col = f"{m}{suf}_kcal"
            sub_rows.append({"Subset": sub_name, "Ref": ref_col, "Method": m, **calc_metrics(y_ref, sdf[col].to_numpy())})
    df_metrics = pd.DataFrame(sub_rows)
    df_metrics.to_csv(OUT_DIR / "MLIP_Subset_Metrics_vs_DFTCP.csv", index=False)

    # ---- 2. Angular frustration audit (isodistant sigma-hole vs C3v controls) ----
    isodist_subs = ["4-F", "4-Cl", "4-Br", "4-I", "4-CN"]
    c3v_subs = ["4-CH3", "4-CF3"]
    ang_rows = []
    for sub in isodist_subs + c3v_subs:
        pock = df42[(df42["substituent"] == sub) & (df42["regime"] == "Pocket_MD")].iloc[0]
        iso = df42[(df42["substituent"] == sub) & (df42["regime"] == "IsoDist_180")].iloc[0]
        opt = df42[(df42["substituent"] == sub) & (df42["regime"] == "Ideal_180_Opt")].iloc[0]
        d_min_shift = round(float(iso["min_inter_A"] - pock["min_inter_A"]), 3)
        grp = "Isodistant_SigmaHole" if sub in isodist_subs else "C3v_Steric_Control"
        row = {
            "group": grp, "substituent": sub,
            "d_axis_MD_A": round(float(pock["d_axis_A"]), 3),
            "theta1_MD_deg": round(float(pock["theta1_deg"]), 1),
            "delta_min_inter_A": d_min_shift,
            "dE_ang_DFTCP": round(float(pock["DFT_CP_kcal"] - iso["DFT_CP_kcal"]), 3),
            "dE_ang_SAPT0": round(float(pock["SAPT0_Total_kcal"] - iso["SAPT0_Total_kcal"]), 3),
            "dE_tot_DFTCP": round(float(pock["DFT_CP_kcal"] - opt["DFT_CP_kcal"]), 3),
        }
        for m in models:
            col = f"{m}_kcal"
            val_ang = float(pock[col] - iso[col])
            row[f"dE_ang_{m}"] = round(val_ang, 3)
            row[f"Err_dE_ang_{m}"] = round(val_ang - row["dE_ang_DFTCP"], 3)
            row[f"dE_tot_{m}"] = round(float(pock[col] - opt[col]), 3)
        ang_rows.append(row)
    df_ang = pd.DataFrame(ang_rows)
    df_ang.to_csv(OUT_DIR / "MLIP_Angular_Damping_Audit.csv", index=False)

    # ---- 3. 180-deg Scan Equilibrium & Well-Depth Audit (vs DFT-CP & SAPT0) ----
    df_scan = df95[df95["series"].astype(str).str.contains("Scan180", case=False, na=False)].copy()
    scan_rows = []
    for sub in isodist_subs + c3v_subs:
        sub_s = df_scan[df_scan["substituent"] == sub].drop_duplicates(subset=["d_axis_A"]).sort_values("d_axis_A")
        if sub_s.empty:
            continue
        opt_row = df42[(df42["substituent"] == sub) & (df42["regime"] == "Ideal_180_Opt")].iloc[0]
        d_arr = sub_s["d_axis_A"].to_numpy()
        d_sapt, e_sapt, st_sapt = fit_parabolic_min(d_arr, sub_s["SAPT0_Total_kcal"].to_numpy())
        row = {
            "substituent": sub, "SAPT0_status": st_sapt,
            "d_opt_SAPT0_A": d_sapt, "E_min_SAPT0_kcal": e_sapt,
            "DFTCP_Ideal180_kcal": round(float(opt_row["DFT_CP_kcal"]), 3),
        }
        for m in models:
            dm, em, stm = fit_parabolic_min(d_arr, sub_s[f"{m}_kcal"].to_numpy())
            row[f"status_{m}"] = stm
            row[f"d_opt_{m}_A"] = dm
            row[f"dd_opt_{m}_vs_SAPT0_A"] = round(dm - d_sapt, 4) if (not np.isnan(dm) and not np.isnan(d_sapt)) else np.nan
            row[f"{m}_at_Ideal180_kcal"] = round(float(opt_row[f"{m}_kcal"]), 3)
            row[f"Err_{m}_vs_DFTCP_Ideal180"] = round(float(opt_row[f"{m}_kcal"] - opt_row["DFT_CP_kcal"]), 3)
            row[f"Curve_MAE_{m}_vs_SAPT0"] = round(float(np.mean(np.abs(sub_s[f"{m}_kcal"] - sub_s["SAPT0_Total_kcal"]))), 3)
        scan_rows.append(row)
    df_scan_min = pd.DataFrame(scan_rows)
    df_scan_min.to_csv(OUT_DIR / "MLIP_180Scan_Minima_Audit.csv", index=False)

    # ---- 4. Special Control Systems Audit (C6F5I, Pauli Wall, 4-CH3 Rotor, Block 5A/5B gaps) ----
    ctrl_rows = []
    for cid, label in [
        ("NMA_C6F5I_Ref_180",      "ChargeTransfer_XB_Ref (d=2.80 A, 180 deg)"),
        ("FullHis96_4CF3_4HG7",    "Pauli_Steric_Wall (min_inter=2.14 A)"),
        ("FullHis96_4I_4HG7",      "FullHis96_HeavyHalogen (4-I)"),
        ("FullHis96_4OCH3_4HG7",   "FullHis96_StrongestGasPhase (4-OCH3)"),
        ("FullHis96_24DiOMe_4HG7", "Archived_Paper2_Check (2,4-DiOMe)"),
    ]:
        hit = df42[df42["dimer_id"] == cid]
        if hit.empty:
            continue
        r0 = hit.iloc[0]
        rec = {"control": label, "dimer_id": cid, "Ref_DFTCP": round(float(r0["DFT_CP_kcal"]), 3), "SAPT0": round(float(r0["SAPT0_Total_kcal"]), 3)}
        for m in models:
            rec[m] = round(float(r0[f"{m}_kcal"]), 3)
            rec[f"Err_{m}"] = round(float(r0[f"{m}_kcal"] - r0["DFT_CP_kcal"]), 3)
        ctrl_rows.append(rec)

    # 4-CH3 300 K Rotor audit
    df_rot = df95[df95["dimer_id"].str.contains("Rotor", case=False, na=False) | df95["series"].astype(str).str.contains("Rotor", case=False, na=False)]
    rotor_summary = {}
    if not df_rot.empty:
        def boltz_mean(vals):
            v = np.asarray(vals, dtype=float)
            w = np.exp(-(v - np.min(v)) / RT_300K)
            return float(np.sum(w * v) / np.sum(w)), float(np.max(v) - np.min(v))
        bm_s, sp_s = boltz_mean(df_rot["SAPT0_Total_kcal"])
        rotor_summary["SAPT0_def2SVPD"] = {"N_angles": int(len(df_rot)), "Boltz300K_kcal": round(bm_s, 3), "Span_kcal": round(sp_s, 3)}
        for m in models:
            bm, sp = boltz_mean(df_rot[f"{m}_kcal"])
            rotor_summary[m] = {"Boltz300K_kcal": round(bm, 3), "Span_kcal": round(sp, 3)}

    df_ctrl = pd.DataFrame(ctrl_rows)
    df_ctrl.to_csv(OUT_DIR / "MLIP_Control_Systems_Audit.csv", index=False)

    # ---- 5. Block 5A & 5B Key Physical Diagnostics ----
    b5a_summary = {}
    if df5a is not None:
        r90 = df5a[df5a["phi_target_deg"] == 90].iloc[0]
        r180 = df5a[df5a["phi_target_deg"] == 180].iloc[0]
        b5a_summary["DFT_wB97XD"] = {"Barrier_90deg_kcal": round(float(r90["dE_vs_0deg_kcal"]), 3), "dE_180_minus_0_kcal": round(float(r180["dE_vs_0deg_kcal"]), 3)}
        for m in models:
            col = f"{m}_dE_vs_0deg_kcal"
            b5a_summary[m] = {
                "Barrier_90deg_kcal": round(float(r90[col]), 3),
                "Barrier_err_kcal": round(float(r90[col] - r90["dE_vs_0deg_kcal"]), 3),
                "dE_180_minus_0_kcal": round(float(r180[col]), 3),
                "MAE_8pts_kcal": round(float(np.mean(np.abs(df5a[col] - df5a["dE_vs_0deg_kcal"]))), 3),
            }

    b5b_gaps = {}
    if df5b is not None:
        by_cid = df5b.set_index("complex_id")
        for m_lbl, col in [("DFT_Bind_CP", "DFT_Bind_CP_kcal")] + [(m, f"{m}_Bind_kcal") for m in models]:
            g = {}
            if "4OCH3_H2O" in by_cid.index and "4Cl_H2O_HB" in by_cid.index:
                g["4OCH3_minus_4ClHB_kcal"] = round(float(by_cid.loc["4OCH3_H2O", col] - by_cid.loc["4Cl_H2O_HB", col]), 3)
            for hal in ("4Cl", "4Br", "4I"):
                if f"{hal}_H2O_XB" in by_cid.index and f"{hal}_H2O_HB" in by_cid.index:
                    g[f"{hal}_XB_minus_HB_kcal"] = round(float(by_cid.loc[f"{hal}_H2O_XB", col] - by_cid.loc[f"{hal}_H2O_HB", col]), 3)
            b5b_gaps[m_lbl] = g

    diag = {
        "models": models,
        "paper1_unique_40": {m: calc_metrics(df_p1["DFT_CP_kcal"].to_numpy(), df_p1[f"{m}_kcal"].to_numpy()) for m in models},
        "angular_damping_MAE_isodist5_kcal": {m: round(float(np.mean(np.abs(df_ang[df_ang["group"] == "Isodistant_SigmaHole"][f"Err_dE_ang_{m}"]))), 3) for m in models},
        "angular_damping_MAE_hal4_kcal": {m: round(float(np.mean(np.abs(df_ang[df_ang["substituent"].isin(["4-F", "4-Cl", "4-Br", "4-I"])][f"Err_dE_ang_{m}"]))), 3) for m in models},
        "rotor_4CH3_300K": rotor_summary,
        "block5a_4OCH3_torsion": b5a_summary,
        "block5b_hydration_gaps": b5b_gaps,
        "error_correlations_Paper1_40": {},
    }
    for m in models:
        err = df_p1[f"{m}_kcal"] - df_p1["DFT_CP_kcal"]
        r_ex, p_ex = stats.pearsonr(df_p1["SAPT0_Exch_kcal"], err)
        r_dp, p_dp = stats.pearsonr(df_p1["SAPT0_Disp_kcal"], err)
        diag["error_correlations_Paper1_40"][m] = {
            "r_err_vs_Exch": round(float(r_ex), 4), "p_Exch": float(f"{p_ex:.2e}"),
            "r_err_vs_Disp": round(float(r_dp), 4), "p_Disp": float(f"{p_dp:.2e}"),
        }
    (OUT_DIR / "mlip_audit_summary.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")

    # ---- 6. Publication 2x2 Figure (600 DPI PNG + Vector PDF) ----
    plt.rcParams.update({"font.size": 9.5, "axes.labelsize": 10.5, "axes.titlesize": 10.8})
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 10.6), dpi=150)
    (axA, axB), (axC, axD) = axes

    palette = {"AIMNet2": "#1f77b4", "MACE_OFF23_M": "#ff7f0e", "MACE_OFF23_L": "#2ca02c", "MACE_OMOL": "#9467bd"}

    # Panel A: Parity scatter on clean Paper #1 (N=40)
    lims_a = [-8.0, 5.5]
    axA.plot(lims_a, lims_a, "k--", lw=1.1, label="Exact DFT-CP")
    axA.fill_between(lims_a, [v - 1.0 for v in lims_a], [v + 1.0 for v in lims_a], color="gray", alpha=0.14, label="±1.0 kcal/mol")
    is_fh = df_p1["series"] == "Full_His96"
    is_ref = df_p1["dimer_id"] == "NMA_C6F5I_Ref_180"
    is_other = (~is_fh) & (~is_ref)
    for m in models:
        c = palette.get(m, "#d62728")
        met = diag["paper1_unique_40"][m]
        axA.scatter(df_p1.loc[is_other, "DFT_CP_kcal"], df_p1.loc[is_other, f"{m}_kcal"], s=32, alpha=0.82, color=c, marker="o",
                    label=f"{m} (MAE={met['MAE_kcal']:.2f}, r={met['Pearson_r']:.3f})")
        axA.scatter(df_p1.loc[is_fh, "DFT_CP_kcal"], df_p1.loc[is_fh, f"{m}_kcal"], s=46, alpha=0.90, color=c, marker="^", edgecolors="black", lw=0.4)
        axA.scatter(df_p1.loc[is_ref, "DFT_CP_kcal"], df_p1.loc[is_ref, f"{m}_kcal"], s=90, alpha=0.95, color=c, marker="*", edgecolors="black", lw=0.5)
    axA.set_xlim(lims_a); axA.set_ylim(lims_a)
    axA.set_xlabel(r"Reference $\Delta E_{\mathrm{DFT-CP}}$ ($\omega$B97X-D/def2-TZVPD) [kcal/mol]")
    axA.set_ylabel(r"MLIP $\Delta E_{\mathrm{int}}$ [kcal/mol]")
    axA.set_title(r"A. Paper #1 Supramolecular Benchmark ($N=40$: $\circ$ NMA/Trp23, $\triangle$ His96, star: C$_6$F$_5$I)")
    axA.legend(loc="upper left", fontsize=8.0, frameon=True)
    axA.grid(True, alpha=0.25)

    # Panel B: Angular frustration (isodistant sigma-hole | C3v steric controls)
    x_b = np.arange(len(df_ang))
    bar_spec = [("dE_ang_DFTCP", "DFT-CP (Ref)", "#222222")] + [(f"dE_ang_{m}", m, palette.get(m, "#d62728")) for m in models]
    w_b = 0.84 / len(bar_spec)
    for k, (col, lbl, ch) in enumerate(bar_spec):
        off = (k - (len(bar_spec) - 1) / 2.0) * w_b
        axB.bar(x_b + off, df_ang[col], width=w_b, label=lbl, color=ch, alpha=0.90, edgecolor="black", lw=0.35)
    axB.axhline(0.0, color="black", lw=0.9)
    axB.set_ylim(-1.95, 2.75)
    axB.axvline(len(isodist_subs) - 0.5, color="#555555", ls=":", lw=1.3)
    axB.text(2.0, axB.get_ylim()[1] * 0.90, r"Isodistant ($\Delta d_{\min}=0$)", ha="center", fontsize=8.5, color="#333333")
    axB.text(5.5, axB.get_ylim()[1] * 0.90, r"$C_{3v}$ ($\Delta d_{\min}>0.58$ Å)", ha="center", fontsize=8.5, color="#555555")
    axB.set_xticks(x_b); axB.set_xticklabels(df_ang["substituent"])
    axB.set_ylabel(r"$\Delta\Delta E_{\mathrm{ang}} = \Delta E_{\mathrm{Pocket\_MD}} - \Delta E_{\mathrm{IsoDist\_180}}$ [kcal/mol]")
    axB.set_title(r"B. Angular $\sigma$-Hole Frustration ($\theta_1 \approx 135^\circ$ vs $180^\circ$)")
    axB.legend(loc="lower left", fontsize=7.8, frameon=True, ncol=2)
    axB.grid(True, axis="y", alpha=0.25)

    # Panel C: Block 5B Hydration Matrix (12 complexes, adiabatic Bind)
    if df5b is not None:
        lims_c = [-6.5, 1.0]
        axC.plot(lims_c, lims_c, "k--", lw=1.1, label="Exact DFT-CP Bind")
        axC.fill_between(lims_c, [v - 0.5 for v in lims_c], [v + 0.5 for v in lims_c], color="gray", alpha=0.14, label="±0.5 kcal/mol")
        is_xb = df5b["complex_id"].str.endswith("_XB")
        for m in models:
            c = palette.get(m, "#d62728")
            met5b = calc_metrics(df5b["DFT_Bind_CP_kcal"].to_numpy(), df5b[f"{m}_Bind_kcal"].to_numpy())
            axC.scatter(df5b.loc[~is_xb, "DFT_Bind_CP_kcal"], df5b.loc[~is_xb, f"{m}_Bind_kcal"], s=36, color=c, marker="o", alpha=0.85,
                        label=f"{m} (MAE={met5b['MAE_kcal']:.2f}, r={met5b['Pearson_r']:.3f})")
            axC.scatter(df5b.loc[is_xb, "DFT_Bind_CP_kcal"], df5b.loc[is_xb, f"{m}_Bind_kcal"], s=54, color=c, marker="s", edgecolors="black", lw=0.5)
        axC.set_xlim(lims_c); axC.set_ylim(lims_c)
        axC.set_xlabel(r"Reference $\Delta E_{\mathrm{bind,CP}}$ ($\omega$B97X-D/def2-TZVPD) [kcal/mol]")
        axC.set_ylabel(r"MLIP $\Delta E_{\mathrm{bind}}$ (incl. $E_{\mathrm{def}}$) [kcal/mol]")
        axC.set_title(r"C. Block 5B Micro-Hydration ($N=12$: squares: Axial XB, circles: HB/$\pi$)")
        axC.legend(loc="upper left", fontsize=8.0, frameon=True)
        axC.grid(True, alpha=0.25)

    # Panel D: Block 5A 4-OCH3 Torsion Profile (0..90 deg + 180 deg)
    if df5a is not None:
        s90 = df5a[df5a["phi_target_deg"] <= 90].sort_values("phi_target_deg")
        axD.plot(s90["phi_target_deg"], s90["dE_vs_0deg_kcal"], "ko-", lw=2.0, ms=5.5, label="DFT Reference (wB97X-D)")
        for m in models:
            c = palette.get(m, "#d62728")
            axD.plot(s90["phi_target_deg"], s90[f"{m}_dE_vs_0deg_kcal"], marker="s", ms=4.5, lw=1.5, ls="--", color=c,
                     label=f"{m} (90°={b5a_summary[m]['Barrier_90deg_kcal']:.2f})")
        axD.set_xlabel(r"Dihedral $\phi(\mathrm{C5-C4-O1-CH}_3)$ [deg]")
        axD.set_ylabel(r"$\Delta E_{\mathrm{rot}}(\phi)$ relative to $\phi=0^\circ$ [kcal/mol]")
        axD.set_title(r"D. Block 5A Methoxy Conjugation Barrier (4-OCH$_3$)")
        axD.set_xticks([0, 15, 30, 45, 60, 75, 90])
        axD.legend(loc="upper left", fontsize=8.2, frameon=True)
        axD.grid(True, alpha=0.25)

    fig.tight_layout()
    png_p = OUT_DIR / "Fig_Block6_MLIP_Benchmark.png"
    pdf_p = OUT_DIR / "Fig_Block6_MLIP_Benchmark.pdf"
    fig.savefig(png_p, dpi=600)
    fig.savefig(pdf_p)
    plt.close(fig)

    zip_path = BASE_DIR / "Block6_MLIP_Results.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(OUT_DIR.glob("*.csv")) + sorted(OUT_DIR.glob("*.json")) + [png_p, pdf_p]:
            if p.exists():
                zf.write(p, arcname=p.name)

    key_subs = ["Paper1_Unique_40", "Pocket_MD (7)", "Trp23_Leu54_Cutoff (3)", "Full_His96_Paper1 (9)", "Pauli_Wall_Exch_gt5", "Block5B_Hydration_Bind (12)"]
    print("=== BLOCK 6C: KEY METRICS VS DFT-CP (kcal/mol) ===", flush=True)
    print(df_metrics[df_metrics["Subset"].isin(key_subs)][["Subset", "Method", "N", "Pearson_r", "Spearman_rho", "MAE_kcal", "RMSE_kcal", "MSE_bias_kcal"]].to_string(index=False), flush=True)
    print("\n=== ANGULAR FRUSTRATION AUDIT (Pocket_MD - IsoDist_180) ===", flush=True)
    print(df_ang[["group", "substituent", "delta_min_inter_A", "dE_ang_DFTCP"] + [f"dE_ang_{m}" for m in models]].to_string(index=False), flush=True)
    print("\n=== CONTROL SYSTEMS (C6F5I, Pauli Wall, FullHis96) ===", flush=True)
    print(df_ctrl.to_string(index=False), flush=True)
    print(f"\n[DONE] Archive ready: {zip_path}", flush=True)


if __name__ == "__main__":
    main()
