#!/usr/bin/env python3
"""
Block 7C: Ensemble Thermodynamic Analysis & 2x2 Publication Figure (600 DPI)
- Replicate-level (N=3) mean ± SD for Full_His96, NMA(His96:C=O), and Stack+Flank decomposition.
- Direct comparison of thermal 300 K MD ensemble vs static 4HG7 crystal (showing steric wall relaxation
  of 4-CF3 and 4-I) and vs static Pocket_MD / Ideal_180_Opt DFT-CP.
- Transient halogen-bond excursion statistics (% frames with theta1 >= 150 deg or dE_NMA <= -1.0 kcal/mol).
- Face-to-face (tilt < 45 deg) vs Edge-to-face (tilt >= 45 deg) energy breakdown.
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
OUT_DIR = BASE_DIR / "results_block7_md_mlip"
SUB_ORDER = ["4-H", "4-F", "4-Cl", "4-Br", "4-I", "4-CH3", "4-CF3", "4-CN", "4-OCH3"]


def main():
    df = pd.read_csv(OUT_DIR / "MD_MACE_OMOL_All_1377Frames.csv")
    df_b6 = pd.read_csv(BASE_DIR / "results_block6_mlip" / "Merged_42Dimers_SAPT0_DFTCP_MLIP.csv")

    # 1. Per-replicate means (N=27)
    rep_df = df.groupby(["substituent", "rep"], sort=False).agg(
        N_frames=("frame_idx", "count"),
        FullHis96_mean=("dE_FullHis96_kcal", "mean"),
        NMA_mean=("dE_NMA_kcal", "mean"),
        StackFlank_mean=("dE_StackFlank_kcal", "mean"),
        dXO_med=("d_X_O_A", "median"),
        th1_med=("theta1_deg", "median"),
        tilt_med=("ring_tilt_deg", "median"),
        e2f_pct=("ring_tilt_deg", lambda s: 100.0 * (s >= 45.0).mean()),
    ).reset_index()
    rep_df.to_csv(OUT_DIR / "MD_MACE_OMOL_ByReplicate_27.csv", index=False)

    # 2. Substituent summary (N=9, replicate mean ± SD + pooled stats + static refs)
    sum_rows = []
    for sub in SUB_ORDER:
        sub_f = df[df["substituent"] == sub]
        sub_r = rep_df[rep_df["substituent"] == sub]

        # Static 4HG7 crystal references (DFT-CP & MACE-OMOL)
        fh_ref = df_b6[(df_b6["substituent"] == sub) & (df_b6["series"] == "Full_His96")]
        crys_dft = float(fh_ref["DFT_CP_kcal"].iloc[0]) if not fh_ref.empty else np.nan
        crys_omol = float(fh_ref["MACE_OMOL_kcal"].iloc[0]) if not fh_ref.empty else np.nan

        pock_ref = df_b6[(df_b6["substituent"] == sub) & (df_b6["regime"] == "Pocket_MD")]
        pock_dft = float(pock_ref["DFT_CP_kcal"].iloc[0]) if not pock_ref.empty else np.nan
        opt_ref = df_b6[(df_b6["substituent"] == sub) & (df_b6["regime"] == "Ideal_180_Opt")]
        opt_dft = float(opt_ref["DFT_CP_kcal"].iloc[0]) if not opt_ref.empty else np.nan

        # Live geometry correlations with NMA energy
        r_th1 = float(stats.pearsonr(sub_f["theta1_deg"], sub_f["dE_NMA_kcal"])[0])
        r_dxo = float(stats.pearsonr(sub_f["d_X_O_A"], sub_f["dE_NMA_kcal"])[0])
        r_tilt = float(stats.pearsonr(sub_f["ring_tilt_deg"], sub_f["dE_FullHis96_kcal"])[0])

        # f2f vs e2f stacking energy
        f2f = sub_f[sub_f["ring_tilt_deg"] < 45.0]["dE_FullHis96_kcal"]
        e2f = sub_f[sub_f["ring_tilt_deg"] >= 45.0]["dE_FullHis96_kcal"]

        fh_mean = float(sub_r["FullHis96_mean"].mean())
        nma_mean = float(sub_r["NMA_mean"].mean())
        st_mean = float(sub_r["StackFlank_mean"].mean())

        sum_rows.append({
            "substituent": sub,
            "N_frames": int(len(sub_f)),
            "FullHis96_MD_mean": round(fh_mean, 3),
            "FullHis96_rep_SD": round(float(sub_r["FullHis96_mean"].std(ddof=1)), 3),
            "FullHis96_pool_SD": round(float(sub_f["dE_FullHis96_kcal"].std(ddof=1)), 3),
            "FullHis96_4HG7_OMOL": round(crys_omol, 3),
            "FullHis96_4HG7_DFTCP": round(crys_dft, 3),
            "Relax_MD_minus_4HG7_OMOL": round(fh_mean - crys_omol, 3),
            "NMA_MD_mean": round(nma_mean, 3),
            "NMA_rep_SD": round(float(sub_r["NMA_mean"].std(ddof=1)), 3),
            "NMA_pool_SD": round(float(sub_f["dE_NMA_kcal"].std(ddof=1)), 3),
            "NMA_p10_best": round(float(np.percentile(sub_f["dE_NMA_kcal"], 10)), 3),
            "NMA_StaticPocket_DFTCP": round(pock_dft, 3) if not np.isnan(pock_dft) else np.nan,
            "NMA_Ideal180_DFTCP": round(opt_dft, 3) if not np.isnan(opt_dft) else np.nan,
            "StackFlank_MD_mean": round(st_mean, 3),
            "StackFlank_rep_SD": round(float(sub_r["StackFlank_mean"].std(ddof=1)), 3),
            "Pct_NMA_lt_m1kcal": round(100.0 * float((sub_f["dE_NMA_kcal"] <= -1.0).mean()), 1),
            "Pct_th1_ge_150": round(100.0 * float((sub_f["theta1_deg"] >= 150.0).mean()), 1),
            "r_NMA_vs_th1": round(r_th1, 3),
            "r_NMA_vs_dXO": round(r_dxo, 3),
            "r_His96_vs_tilt": round(r_tilt, 3),
            "e2f_pct": round(100.0 * float((sub_f["ring_tilt_deg"] >= 45.0).mean()), 1),
            "FullHis96_f2f_mean": round(float(f2f.mean()), 3) if len(f2f) >= 5 else np.nan,
            "FullHis96_e2f_mean": round(float(e2f.mean()), 3) if len(e2f) >= 5 else np.nan,
        })

    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(OUT_DIR / "MD_MACE_OMOL_Summary_9Ligands.csv", index=False)

    # 3. Publication 2x2 Figure (600 DPI PNG + PDF)
    plt.rcParams.update({"font.size": 9.5, "axes.labelsize": 10.5, "axes.titlesize": 10.6})
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 10.6), dpi=150)
    (axA, axB), (axC, axD) = axes

    x = np.arange(len(SUB_ORDER))

    # Panel A: Dynamic 300 K MD Full_His96 vs Static 4HG7 Crystal
    axA.bar(x - 0.19, df_sum["FullHis96_MD_mean"], width=0.36, yerr=df_sum["FullHis96_rep_SD"], capsize=3.5,
            color="#1f77b4", edgecolor="black", lw=0.5, label="300 K MD Ensemble (MACE-OMOL, N=3 reps)")
    axA.bar(x + 0.19, df_sum["FullHis96_4HG7_OMOL"], width=0.36,
            color="#aec7e8", edgecolor="black", lw=0.5, hatch="//", label="Static 4HG7 Crystal (MACE-OMOL)")
    axA.scatter(x + 0.19, df_sum["FullHis96_4HG7_DFTCP"], color="#d62728", marker="D", s=34, zorder=5,
                label="Static 4HG7 Crystal (DFT-CP Ref)")
    axA.axhline(0.0, color="black", lw=0.9)
    axA.set_xticks(x); axA.set_xticklabels(SUB_ORDER)
    axA.set_ylabel(r"$\Delta E_{\mathrm{int}}(\mathrm{Ar-X} \cdots \mathrm{Full\,His96})$ [kcal/mol]")
    axA.set_title("A. Thermal 300 K MD Relaxation vs Rigid 4HG7 Crystal (Full His96)")
    axA.legend(loc="lower left", fontsize=8.0, frameon=True)
    axA.grid(True, axis="y", alpha=0.25)

    # Panel B: Dynamic Decomposition (Direct Carbonyl NMA vs Imidazole Stacking + Flank)
    axB.bar(x - 0.19, df_sum["NMA_MD_mean"], width=0.36, yerr=df_sum["NMA_rep_SD"], capsize=3.5,
            color="#ff7f0e", edgecolor="black", lw=0.5, label="Direct His96:C=O Contact (NMA, 300 K MD)")
    axB.bar(x + 0.19, df_sum["StackFlank_MD_mean"], width=0.36, yerr=df_sum["StackFlank_rep_SD"], capsize=3.5,
            color="#2ca02c", edgecolor="black", lw=0.5, label="His96 Imidazole Stacking + Flank (Full - NMA)")
    axB.scatter(x - 0.19, df_sum["NMA_Ideal180_DFTCP"], color="black", marker="*", s=72, zorder=5,
                label=r"Ideal $180^\circ$ Linear Minimum (DFT-CP)")
    axB.axhline(0.0, color="black", lw=0.9)
    axB.set_xticks(x); axB.set_xticklabels(SUB_ORDER)
    axB.set_ylabel(r"$\Delta E_{\mathrm{int}}$ Decomposition [kcal/mol]")
    axB.set_title("B. Dynamic Energy Decomposition: Carbonyl Contact vs His96 Stacking")
    axB.legend(loc="lower left", fontsize=8.0, frameon=True)
    axB.grid(True, axis="y", alpha=0.25)

    # Panel C: Distribution of Live NMA Carbonyl Energy Across 153 Frames per Ligand
    data_nma = [df[df["substituent"] == s]["dE_NMA_kcal"].to_numpy() for s in SUB_ORDER]
    bp = axC.boxplot(data_nma, positions=x, widths=0.55, patch_artist=True, showfliers=False,
                     medianprops={"color": "black", "lw": 1.6})
    box_cols = ["#bbbbbb", "#9ecae1", "#6baed6", "#3182bd", "#08519c", "#a1d99b", "#fdae6b", "#e6550d", "#9e9ac8"]
    for patch, col in zip(bp["boxes"], box_cols):
        patch.set_facecolor(col); patch.set_alpha(0.85)
    axC.axhline(0.0, color="black", lw=0.9, ls="--")
    axC.axhline(-1.0, color="#08519c", lw=0.8, ls=":", label=r"$-1.0$ kcal/mol XB threshold")
    axC.set_xticks(x); axC.set_xticklabels(SUB_ORDER)
    axC.set_ylabel(r"Frame-wise $\Delta E_{\mathrm{NMA}}(t)$ [kcal/mol]")
    axC.set_title("C. Thermal Fluctuations of Direct C-X...O=C(His96) Contact (153 frames/ligand)")
    axC.legend(loc="upper left", fontsize=8.2, frameon=True)
    axC.grid(True, axis="y", alpha=0.25)

    # Panel D: Live Angular Frustration in 300 K MD for Halogens (4-F, 4-Cl, 4-Br, 4-I)
    hal_cols = {"4-F": "#9ecae1", "4-Cl": "#6baed6", "4-Br": "#2171b5", "4-I": "#08306b"}
    for hal, col in hal_cols.items():
        sh = df[df["substituent"] == hal]
        axD.scatter(sh["theta1_deg"], sh["dE_NMA_kcal"], s=18, alpha=0.58, color=col,
                    label=f"{hal} (r={stats.pearsonr(sh['theta1_deg'], sh['dE_NMA_kcal'])[0]:+.2f})")
    axD.axhline(0.0, color="black", lw=0.9, ls="--")
    axD.axvline(140.0, color="#666666", lw=0.9, ls=":", label=r"$\theta_1 = 140^\circ$ XB cutoff")
    axD.set_xlabel(r"Live MD Angle $\theta_1(\mathrm{C-X}\cdots\mathrm{O})$ [deg]")
    axD.set_ylabel(r"Live $\Delta E_{\mathrm{NMA}}(t)$ [kcal/mol]")
    axD.set_title(r"D. Real-Time $\sigma$-Hole Angular Modulation in 300 K MD (Halogens)")
    axD.legend(loc="upper right", fontsize=8.2, frameon=True)
    axD.grid(True, alpha=0.25)

    fig.tight_layout()
    png_p = OUT_DIR / "Fig_Block7_MD_MACE_OMOL.png"
    pdf_p = OUT_DIR / "Fig_Block7_MD_MACE_OMOL.pdf"
    fig.savefig(png_p, dpi=600)
    fig.savefig(pdf_p)
    plt.close(fig)

    zip_path = BASE_DIR / "Block7_MD_MACE_OMOL_Results.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in [
            OUT_DIR / "MD_MACE_OMOL_Summary_9Ligands.csv",
            OUT_DIR / "MD_MACE_OMOL_ByReplicate_27.csv",
            OUT_DIR / "MD_MACE_OMOL_All_1377Frames.csv",
            png_p, pdf_p,
        ]:
            if p.exists():
                zf.write(p, arcname=p.name)

    print("=== BLOCK 7C: 300 K MD ENSEMBLE SUMMARY (MACE-OMOL, N=3 REPLICATES, kcal/mol) ===", flush=True)
    cols_show = [
        "substituent", "FullHis96_MD_mean", "FullHis96_rep_SD", "FullHis96_4HG7_OMOL",
        "Relax_MD_minus_4HG7_OMOL", "NMA_MD_mean", "NMA_rep_SD", "StackFlank_MD_mean",
        "Pct_NMA_lt_m1kcal", "r_NMA_vs_th1", "e2f_pct",
    ]
    print(df_sum[cols_show].to_string(index=False), flush=True)
    print("\n=== F2F (tilt < 45 deg) vs E2F (tilt >= 45 deg) FULL HIS96 ENERGY ===", flush=True)
    print(df_sum[["substituent", "e2f_pct", "FullHis96_f2f_mean", "FullHis96_e2f_mean", "r_His96_vs_tilt"]].to_string(index=False), flush=True)
    print(f"\n[DONE] Archive ready: {zip_path}", flush=True)


if __name__ == "__main__":
    main()
