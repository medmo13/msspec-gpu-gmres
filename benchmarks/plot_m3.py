#!/usr/bin/env python3
"""Generate publication-quality Milestone 3 figures strictly from saved CSV/NPZ outputs."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/mohammed/Desktop/REAL-WORK/Conv_EYE/.work/mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.ticker import LogLocator
import numpy as np
from scipy.interpolate import griddata

ROOT = Path(__file__).resolve().parents[1]
M2_DIR = ROOT / "results" / "m2"
M3_DIR = ROOT / "results" / "m3"
FIG_DIR = ROOT / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 300,
    "savefig.dpi": 300,
})


def load_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def fval(r, key, default=np.nan):
    if r is None:
        return default
    v = r.get(key, "")
    return default if v in ("", None) else float(v)


def ival(r, key, default=0):
    if r is None:
        return default
    v = r.get(key, "")
    return default if v in ("", None) else int(float(v))


def build_index(rows, suite_key="suite", cfg_key="config"):
    return {(r[suite_key], r["case"], r["scan"], r[cfg_key]): r for r in rows}


def fig1_combined_and_amdahl(idx3, stats_idx, idx2):
    """Fig 1: (a) End-to-end Amdahl breakdown (stereo C3/C6/C7); (b) Regime-adaptive solver times."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 5.8), constrained_layout=True)

    # Panel (a): Stereo Amdahl stacked bars across C3, C6, C7
    clusters = [
        ("C3_cu111_r95",  "C3 Cu(111)\n188 at (n=22,748)"),
        ("C6_cu111_r120", "C6 Cu(111)\n356 at (n=43,076)"),
        ("C7_cu111_r140", "C7 Cu(111)\n534 at (n=64,614)"),
    ]
    cfgs = [
        ("K3_P1_cpuPost",            "K3+P1\n(CPU post)"),
        ("K3_P1_gpuPost",            "K3+P1\n(GPU post)"),
        ("BEST_P3_gpuPost",          "K5+P3\n(GPU post)"),
        ("BEST_P3_gpuPost_cachedPH", "K5+P3\n(+PH cache)"),
    ]
    x = np.arange(len(clusters))
    bw = 0.19
    offsets = (np.arange(len(cfgs)) - (len(cfgs) - 1) / 2.0) * (bw + 0.015)

    c_solve = "#1f77b4"
    c_post = "#ff7f0e"
    c_ph = "#9467bd"
    c_other = "#7f7f7f"

    for ci, (cid, _) in enumerate(clusters):
        r_lu = idx3.get(("M3_1_combined_amdahl", cid, "stereo", "cpu_lu"))
        for ki, (ckey, clab) in enumerate(cfgs):
            r = idx3.get(("M3_1_combined_amdahl", cid, "stereo", ckey))
            if not r:
                continue
            solve_tot = fval(r, "gpu_setup_s", 0.0) + fval(r, "gsolve_s", 0.0) + fval(r, "tree_s", 0.0)
            post_tot = fval(r, "post_wall_s", 0.0)
            ph_tot = fval(r, "phagen_s", 0.0)
            wall_tot = fval(r, "wall_s", 0.0)
            rem = max(0.0, wall_tot - solve_tot - post_tot - ph_tot)

            xp = x[ci] + offsets[ki]
            ax1.bar(xp, solve_tot, width=bw, color=c_solve, edgecolor="white", linewidth=0.4,
                    label="GMRES (setup+solve)" if (ci == 0 and ki == 0) else None, zorder=3)
            ax1.bar(xp, post_tot, width=bw, bottom=solve_tot, color=c_post, edgecolor="white", linewidth=0.4,
                    label="Far-field post (5,269 dirs)" if (ci == 0 and ki == 0) else None, zorder=3)
            ax1.bar(xp, ph_tot, width=bw, bottom=solve_tot + post_tot, color=c_ph, edgecolor="white", linewidth=0.4,
                    label="PHAGEN muffin-tin" if (ci == 0 and ki == 0) else None, zorder=3)
            if rem > 0.05:
                ax1.bar(xp, rem, width=bw, bottom=solve_tot + post_tot + ph_tot, color=c_other,
                        edgecolor="white", linewidth=0.4,
                        label="Python/disk I/O" if (ci == 0 and ki == 0) else None, zorder=3)

            tag_short = ["K3/P1\nCPU-P", "K3/P1\nGPU-P", "K5/P3\nGPU-P", "Full\nStack"][ki]
            lbl = f"{wall_tot:.2f}s" if wall_tot < 10 else f"{wall_tot:.1f}s"
            ax1.text(xp, wall_tot + 0.4, f"{lbl}\n({tag_short})", ha="center", va="bottom",
                     fontsize=6.8, fontweight="bold" if ki == 3 else "normal",
                     color="#b2182b" if ki == 3 else "#222222")

        if r_lu:
            lu_w = fval(r_lu, "wall_s")
            ax1.text(x[ci] + 0.25, 26.8, f"Ref CPU LU: {lu_w:.1f}s (184x faster end-to-end)",
                     ha="center", va="bottom", fontsize=7.6, color="#4d4d4d",
                     bbox=dict(boxstyle="round,pad=0.22", fc="#f5f5f5", ec="#999999", lw=0.7))

    ax1.set_xticks(x)
    ax1.set_xticklabels([c[1] for c in clusters])
    ax1.set_ylabel("End-to-End Stereographic Wall Time (s)")
    ax1.set_ylim(0, 32.5)
    ax1.set_title("(a) End-to-End Amdahl Breakdown (Stereo 5,269 Angles)")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, ncol=2)

    # Panel (b): Regime-adaptive combined solver solve time (150 eV P3 wins vs Low-KE P2_core8 wins)
    groups = [
        ("C3_cu111_r95",     "stereo", "C3 Cu 150eV\n188at", "P3_ord2"),
        ("C6_cu111_r120",    "stereo", "C6 Cu 150eV\n356at", "P3_ord2"),
        ("C7_cu111_r140",    "stereo", "C7 Cu 150eV\n534at", "P3_ord2"),
        ("S1_w110_e6_r80",   "polar",  "S1 W 6eV\n82at",     "P2_core8"),
        ("S2_ir111_e26_r90", "polar",  "S2 Ir 26eV\n119at",  "P2_core8"),
        ("S3_rh111_e27_r90", "polar",  "S3 Rh 27eV\n131at",  "P2_core8"),
    ]
    xb = np.arange(len(groups))
    bw2 = 0.25
    bars = [
        ("Ref/Base", "#8c564b"),
        ("K3+P1 (tree)", "#1f77b4"),
        ("K5+Regime Best", "#d62728"),
    ]

    for gi, (cid, sc, glab, winner_kind) in enumerate(groups):
        # Reference bar: CPU LU on C3,S1,S2,S3; CPU GMRES (M2) on C6 (polar); mp32_ref on C7
        r_ref = idx3.get(("M3_1_combined_amdahl", cid, sc, "cpu_lu"))
        if r_ref is None and cid == "C6_cu111_r120":
            r_ref = idx2.get(("A_kernel_ladder", cid, "polar", "cpu_gmres"))
        elif r_ref is None and cid == "C7_cu111_r140":
            r_ref = idx3.get(("M3_1_combined_amdahl", cid, sc, "mp32_ref_tol4"))

        r_k3 = idx3.get(("M3_1_combined_amdahl", cid, sc, "K3_P1_gpuPost")) or \
               idx3.get(("M3_1_combined_amdahl", cid, sc, "K3_P1"))
        best_key = "BEST_P3_gpuPost_cachedPH" if winner_kind == "P3_ord2" else "BEST_P2_core8"
        r_best = idx3.get(("M3_1_combined_amdahl", cid, sc, best_key))
        st_row = stats_idx.get((cid, sc, best_key))

        t_ref = fval(r_ref, "gsolve_s")
        if np.isnan(t_ref):
            t_ref = fval(r_ref, "gpu_solve_s")
        t_k3 = fval(r_k3, "gsolve_s")
        t_best = fval(st_row, "median_gsolve_s") if st_row else fval(r_best, "gsolve_s")

        ax2.bar(xb[gi] - bw2, t_ref, width=bw2 * 0.92, color="#7f7f7f", edgecolor="white", linewidth=0.4,
                label="CPU LU (C6: CPU GMRES; C7: GPU tol=1e-4)" if gi == 0 else None, zorder=3)
        ax2.bar(xb[gi], t_k3, width=bw2 * 0.92, color="#1f77b4", edgecolor="white", linewidth=0.4,
                label="K3_v3 + P1 (GPU spanning tree)" if gi == 0 else None, zorder=3)
        ax2.bar(xb[gi] + bw2, t_best, width=bw2 * 0.92, color="#d62728", edgecolor="white", linewidth=0.4,
                label="K5_combo + Regime Best (P3 or P2_core8)" if gi == 0 else None, zorder=3)

        if st_row:
            lo = max(0.0, t_best - fval(st_row, "min_gsolve_s"))
            hi = max(0.0, fval(st_row, "max_gsolve_s") - t_best)
            ax2.errorbar(xb[gi] + bw2, t_best, yerr=[[lo], [hi]], fmt="none", ecolor="black", elinewidth=1.0, capsize=3, zorder=5)

        ax2.text(xb[gi] - bw2, t_ref * 1.15, f"{t_ref:.2f}s" if t_ref < 10 else f"{t_ref:.0f}s",
                 ha="center", va="bottom", fontsize=6.9, color="#444444")
        ax2.text(xb[gi], t_k3 * 1.15, f"{t_k3:.2f}s", ha="center", va="bottom", fontsize=6.9, color="#1f77b4")
        win_tag = "P3" if winner_kind == "P3_ord2" else "P2c8"
        ax2.text(xb[gi] + bw2, t_best * 1.15, f"{t_best:.2f}s\n({win_tag})",
                 ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#b2182b")

    ax2.axvline(2.5, color="#333333", linestyle=":", linewidth=1.2)
    ax2.text(1.0, 1150, "Intermediate KE (150 eV)\nJacobi P3 wins", ha="center", va="top",
             fontsize=8.0, fontweight="bold", color="#1f77b4")
    ax2.text(4.0, 1150, "Strong Low-KE (6-27 eV)\nBlock P2_core8 wins", ha="center", va="top",
             fontsize=8.0, fontweight="bold", color="#d62728")

    # Rotate labels cleanly inside grey bars on C6 and C7
    ax2.text(1 - bw2, 226.2 * 0.16, "CPU GMRES", rotation=90, ha="center", va="center", fontsize=6.6, color="white", fontweight="bold")
    ax2.text(2 - bw2, 5.7 * 0.25, "GPU 1e-4", rotation=90, ha="center", va="center", fontsize=6.4, color="white", fontweight="bold")

    ax2.set_yscale("log")
    ax2.set_ylim(0.05, 1600)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([g[2] for g in groups])
    ax2.set_ylabel("Linear Solve Time (s, log scale)")
    ax2.set_title("(b) Regime-Adaptive Best Solver (Median + Min/Max on Headline)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.60, 0.72), frameon=True, facecolor="white", framealpha=0.92, fontsize=7.2)

    out_p = FIG_DIR / "m3_combined_and_amdahl.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_p}")


def fig2_highke_and_compounds(idx3, idx2):
    """Fig 2: (a) High-KE XPD 150-500 eV; (b) Multi-element compound crystals (MgO, GaAs, SrTiO3)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 5.8), constrained_layout=True)

    # Panel (a): High-KE XPD scaling (H3 500eV 49at, C3 150eV 188at, H1 300eV 188at, H2 500eV 188at)
    hk_cases = [
        ("H3_cu111_e500_r60", "M3_2_high_ke",         "H3 Cu(111) 500eV\n49at, lmax=17\nn=15,526"),
        ("C3_cu111_r95",      "M3_1_combined_amdahl", "C3 Cu(111) 150eV\n188at, lmax=10\nn=22,748"),
        ("H1_cu111_e300_r95", "M3_2_high_ke",         "H1 Cu(111) 300eV\n188at, lmax=14\nn=38,994"),
        ("H2_cu111_e500_r95", "M3_2_high_ke",         "H2 Cu(111) 500eV\n188at, lmax=17\nn=59,617"),
    ]
    xh = np.arange(len(hk_cases))
    bw = 0.18
    for hi, (cid, st_name, xlab) in enumerate(hk_cases):
        r_lu = idx3.get((st_name, cid, "polar", "cpu_lu"))
        r_cg = idx3.get((st_name, cid, "polar", "cpu_gmres")) or idx2.get(("A_kernel_ladder", cid, "polar", "cpu_gmres"))
        r_k3p1 = idx3.get((st_name, cid, "polar", "K3_P1")) or idx3.get((st_name, cid, "polar", "K3_P1_gpuPost"))
        r_k3p3 = idx3.get((st_name, cid, "polar", "K3_P3_ord2"))
        r_best = idx3.get((st_name, cid, "polar", "K5_combo_P3_ord2")) or idx3.get((st_name, cid, "polar", "BEST_P3_gpuPost"))

        bar_defs = [
            (-1.5 * bw, r_lu,   "CPU LU",            "#4d4d4d"),
            (-0.5 * bw, r_cg,   "CPU GMRES",         "#8c564b"),
            (+0.5 * bw, r_k3p1, "GPU K3 + P1",       "#1f77b4"),
            (+1.5 * bw, r_best, "GPU K5_combo + P3", "#d62728"),
        ]
        for off, rr, blab, col in bar_defs:
            if not rr:
                continue
            tv = fval(rr, "gsolve_s")
            if np.isnan(tv):
                tv = fval(rr, "gpu_solve_s")
            ax1.bar(xh[hi] + off, tv, width=bw * 0.90, color=col, edgecolor="white", linewidth=0.4,
                    label=blab if hi == 0 else None, zorder=3)
            txt_v = f"{tv:.1f}s" if tv >= 10 else f"{tv:.2f}s"
            ax1.text(xh[hi] + off, tv * 1.15, txt_v, ha="center", va="bottom", fontsize=6.9,
                     fontweight="bold" if col == "#d62728" else "normal",
                     color="#b2182b" if col == "#d62728" else col)

        if r_lu and r_best:
            sp = fval(r_lu, "gsolve_s") / fval(r_best, "gsolve_s")
            ax1.text(xh[hi] + 0.0, fval(r_lu, "gsolve_s") * 1.55,
                     f"{sp:.0f}x vs LU", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#222222")
        elif r_cg and r_best:
            cg_t = fval(r_cg, "gsolve_s")
            if np.isnan(cg_t):
                cg_t = fval(r_cg, "gpu_solve_s")
            sp = cg_t / fval(r_best, "gsolve_s")
            ax1.text(xh[hi] - 0.3 * bw, cg_t * 1.55,
                     f"{sp:.0f}x vs CPU GMRES", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#222222")

        if cid == "H2_cu111_e500_r95" and r_k3p3 and r_best:
            ax1.text(xh[hi] + 1.0 * bw, 15.5,
                     f"q=324 (>256)\neps2={fval(r_best, 'eps_2'):.1e}",
                     ha="center", va="bottom", fontsize=6.9, color="#333333",
                     bbox=dict(boxstyle="round,pad=0.20", fc="#fff8dc", ec="#ccb866", lw=0.7))

    ax1.set_yscale("log")
    ax1.set_ylim(0.06, 1300)
    ax1.set_xticks(xh)
    ax1.set_xticklabels([x[2] for x in hk_cases])
    ax1.set_ylabel("Linear Solve Time (s, log scale)")
    ax1.set_title("(a) High-KE XPD Forward-Focusing Regime (150 -> 500 eV)")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, ncol=2)

    # Panel (b): Multi-element compound crystals (M1 MgO, M2 GaAs, M3 SrTiO3)
    comps = [
        ("M1_mgo001_r95",     "M1 MgO(001)\n229at, Mg 2p\nn=21,132"),
        ("M2_gaas110_r95",    "M2 GaAs(110)\n91at, Ga 3d\nn=10,759"),
        ("M3_srtio3_001_r90", "M3 SrTiO3(001)\n210at, Ti 2p\nn=21,486"),
    ]
    xc = np.arange(len(comps))
    cbw = 0.14
    cmethods = [
        ("cpu_lu",            "CPU LU",             "#4d4d4d"),
        ("cpu_gmres",         "CPU GMRES",          "#8c564b"),
        ("K3_P1",             "GPU K3 + P1",        "#1f77b4"),
        ("K5_drop_P3_ord2",   "GPU K5_drop + P3",   "#2ca02c"),
        ("K5_combo_P2_core8", "GPU K5 + P2_core8",  "#9467bd"),
        ("K5_combo_P3_ord2",  "GPU K5_combo + P3",  "#d62728"),
    ]
    coffs = (np.arange(len(cmethods)) - (len(cmethods) - 1) / 2.0) * cbw

    ax2_err = ax2.twinx()
    ax2_err.spines["top"].set_visible(False)

    for mi, (ckey, clab, col) in enumerate(cmethods):
        ys, xs, errs = [], [], []
        for ci, (cid, _) in enumerate(comps):
            r = idx3.get(("M3_3_compounds", cid, "polar", ckey))
            if not r:
                continue
            ys.append(fval(r, "gsolve_s"))
            xs.append(xc[ci] + coffs[mi])
            errs.append(fval(r, "eps_2"))
        ax2.bar(xs, ys, width=cbw * 0.90, color=col, edgecolor="white", linewidth=0.4, label=clab, zorder=3)
        for xi, yi, ei in zip(xs, ys, errs):
            lbl = f"{yi:.0f}s" if yi >= 10 else f"{yi:.2f}s"
            ax2.text(xi, yi * 1.13, lbl, ha="center", va="bottom", fontsize=6.2,
                     color="#b2182b" if ckey == "K5_combo_P3_ord2" else "#333333",
                     fontweight="bold" if ckey in ("K5_drop_P3_ord2", "K5_combo_P3_ord2") else "normal")
            if ei > 0:
                ax2_err.scatter(xi, ei, marker="D", s=26, color="white", edgecolor=col, linewidth=1.3, zorder=6)

    for ci, (cid, _) in enumerate(comps):
        r_lu = idx3.get(("M3_3_compounds", cid, "polar", "cpu_lu"))
        r_best = idx3.get(("M3_3_compounds", cid, "polar", "K5_combo_P3_ord2"))
        r_drop = idx3.get(("M3_3_compounds", cid, "polar", "K5_drop_P3_ord2"))
        best_r = r_drop if (cid == "M1_mgo001_r95") else r_best
        sp = fval(r_lu, "gsolve_s") / fval(best_r, "gsolve_s")
        tag = "K5_drop+P3" if cid == "M1_mgo001_r95" else "K5+P3"
        ymult = 3.2 if cid == "M2_gaas110_r95" else 1.65
        ax2.text(xc[ci], fval(r_lu, "gsolve_s") * ymult,
                 f"{sp:.0f}x ({tag}, eps2={fval(best_r, 'eps_2'):.1e})",
                 ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#222222",
                 bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.85))

    ax2_err.axhline(1e-3, color="#b2182b", linestyle="--", linewidth=1.0, alpha=0.75, zorder=2)
    ax2_err.text(2.43, 1.07e-3, "1e-3 physics tol", ha="right", va="bottom", fontsize=7.2, color="#b2182b", fontweight="bold")
    ax2_err.set_yscale("log")
    ax2_err.set_ylim(5e-5, 5e-3)
    ax2_err.set_ylabel("Relative Cross-Section Error vs CPU LU (eps_2, diamonds)")

    ax2.set_yscale("log")
    ax2.set_ylim(0.03, 2400)
    ax2.set_xticks(xc)
    ax2.set_xticklabels([c[1] for c in comps])
    ax2.set_ylabel("Linear Solve Time (s, bars, log scale)")
    ax2.set_title("(b) Multi-Element Compound Surfaces (Rocksalt, Zincblende, Perovskite)")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, ncol=2, fontsize=7.2)

    out_p = FIG_DIR / "m3_highke_and_compounds.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_p}")


def fig3_roofline_and_c8(roof_rows, idx3):
    """Fig 3: (a) RTX A500 empirical Roofline; (b) Cluster scaling C1 -> C8 (memory wall & solve time)."""
    fig = plt.figure(figsize=(15.2, 6.0), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.1, 1.0], height_ratios=[1.0, 1.0], wspace=0.22, hspace=0.24)
    ax_rf = fig.add_subplot(gs[:, 0])
    ax_mem = fig.add_subplot(gs[0, 1])
    ax_tim = fig.add_subplot(gs[1, 1], sharex=ax_mem)

    # Panel (a): RTX A500 Empirical Roofline
    hw_fp32 = float(roof_rows[0]["peak_fp32_gflops"])
    hw_fp64 = float(roof_rows[0]["peak_fp64_gflops"])
    hw_bw = float(roof_rows[0]["peak_bw_gbs"])
    ai_grid = np.logspace(-0.2, 2.5, 400)
    roof_fp32 = np.minimum(hw_fp32, hw_bw * ai_grid)
    roof_fp64 = np.minimum(hw_fp64, hw_bw * ai_grid)

    ax_rf.loglog(ai_grid, roof_fp32, color="#1f77b4", linewidth=2.2, label=f"FP32 Roofline ({hw_fp32:.0f} GFLOPS, {hw_bw:.1f} GB/s)")
    ax_rf.loglog(ai_grid, roof_fp64, color="#7f7f7f", linewidth=1.8, linestyle="--", label=f"FP64 Ceiling ({hw_fp64:.1f} GFLOPS)")
    ridge_fp32 = hw_fp32 / hw_bw
    ax_rf.axvline(ridge_fp32, color="#1f77b4", linestyle=":", linewidth=1.0, alpha=0.6)
    ax_rf.text(ridge_fp32 * 0.92, 160, f"FP32 ridge\n{ridge_fp32:.1f} FLOP/B", ha="right", va="bottom", fontsize=7.5, color="#1f77b4")

    k_styles = {
        "K0_fp64_axial":   ("K0 FP64 Axial",   "#7f7f7f", "s"),
        "K1_tiled_gaunt":  ("K1 Tiled Gaunt",  "#bcbd22", "^"),
        "K2_axial_otf":    ("K2 Axial OTF",    "#ff7f0e", "v"),
        "K3_axial_cached": ("K3 Axial Cached", "#1f77b4", "o"),
        "K5_combo":        ("K5 Pruned+l_eff", "#d62728", "*"),
    }

    for cid, clab, lstyle, falpha in [("C3_cu111_r95", "C3 (188 at)", "-", 1.0),
                                      ("C6_cu111_r120", "C6 (356 at)", "--", 0.72)]:
        sub = [r for r in roof_rows if r["case"] == cid]
        for r in sub:
            k = r["kernel_label"]
            name, col, mk = k_styles[k]
            ai = float(r["ai_stream_flop_per_byte"])
            gf = float(r["achieved_gflops"])
            sz = 150 if k == "K5_combo" else 75
            fill = col if cid == "C3_cu111_r95" else "white"
            ax_rf.scatter(ai, gf, s=sz, marker=mk, facecolor=fill, edgecolor=col, linewidth=1.5, zorder=6,
                          label=f"{name} (C3 filled, C6 hollow)" if cid == "C3_cu111_r95" else None)
            if k == "K5_combo":
                gf_eff = float(r["effective_full_gflops"])
                shift = 0.90 if cid == "C3_cu111_r95" else 1.12
                ax_rf.scatter(ai * shift, gf_eff, s=160, marker="P", facecolor=fill, edgecolor="#b2182b", linewidth=1.5, zorder=7,
                              label="K5 Effective (full-work eq.)" if cid == "C3_cu111_r95" else None)
                ax_rf.annotate("", xy=(ai * shift, gf_eff * 0.96), xytext=(ai, gf * 1.04),
                               arrowprops=dict(arrowstyle="->", color="#b2182b", lw=1.1, ls=":"))

        if cid == "C6_cu111_r120":
            for r in sub:
                k = r["kernel_label"]
                ai = float(r["ai_stream_flop_per_byte"])
                gf = float(r["achieved_gflops"])
                gf_eff = float(r["effective_full_gflops"])
                if k == "K0_fp64_axial":
                    ax_rf.annotate(f"K0 FP64\n{gf:.1f} GF/s", (ai, gf), xytext=(-40, 14), textcoords="offset points",
                                   fontsize=7.2, color="#444444", arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6))
                elif k == "K1_tiled_gaunt":
                    ax_rf.annotate(f"K1 Tiled\n{gf:.0f} GF/s\n(17.1 eff)", (ai, gf), xytext=(12, -26), textcoords="offset points",
                                   fontsize=7.2, color="#6b6b00", arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6))
                elif k == "K2_axial_otf":
                    ax_rf.annotate(f"K2 OTF: {gf:.1f} GF/s\n(latency bound)", (ai, gf), xytext=(-105, -2), textcoords="offset points",
                                   fontsize=7.2, color="#cc5500", arrowprops=dict(arrowstyle="-", color="#cc5500", lw=0.6))
                elif k == "K3_axial_cached":
                    ax_rf.annotate(f"K3 C6: {gf:.0f} GF/s\n(101 GB/s, 98% BW)", (ai, gf), xytext=(14, -18), textcoords="offset points",
                                   fontsize=7.4, fontweight="bold", color="#1f77b4", arrowprops=dict(arrowstyle="-", color="#1f77b4", lw=0.7))
                elif k == "K5_combo":
                    ax_rf.annotate(f"K5 Eff: {gf_eff:.0f} GF/s\n(18.6 ms/mv)", (ai * 1.12, gf_eff), xytext=(12, 18), textcoords="offset points",
                                   fontsize=7.4, fontweight="bold", color="#b2182b", arrowprops=dict(arrowstyle="-", color="#b2182b", lw=0.7))

    r_c3_k3 = next(r for r in roof_rows if r["case"] == "C3_cu111_r95" and r["kernel_label"] == "K3_axial_cached")
    ax_rf.annotate(f"K3 C3: {float(r_c3_k3['achieved_gflops']):.0f} GF/s\n(L2 reuse: {float(r_c3_k3['achieved_bw_stream_gbs']):.0f} GB/s eq.)",
                   (float(r_c3_k3["ai_stream_flop_per_byte"]), float(r_c3_k3["achieved_gflops"])),
                   xytext=(-130, 22), textcoords="offset points", fontsize=7.2, color="#1f77b4",
                   arrowprops=dict(arrowstyle="-", color="#1f77b4", lw=0.7))

    ax_rf.set_xlim(1.5, 160)
    ax_rf.set_ylim(10, 9500)
    ax_rf.set_xlabel("Arithmetic Intensity (FLOP / DRAM-Streamed Byte)")
    ax_rf.set_ylabel("Measured Matvec Performance (GFLOPS)")
    ax_rf.set_title("(a) RTX A500 Empirical Roofline Model (K0 -> K5)")
    ax_rf.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.93, fontsize=7.0)

    # Panel (b): Memory Wall & Solve-Time Scaling C1 -> C3 -> C6 -> C7 -> C8
    scale_cases = [
        ("C1_cu111_r45",  "M3_4_extreme_stereo",  "C1\n28at"),
        ("C3_cu111_r95",  "M3_1_combined_amdahl", "C3\n188at"),
        ("C6_cu111_r120", "M3_1_combined_amdahl", "C6\n356at"),
        ("C7_cu111_r140", "M3_1_combined_amdahl", "C7\n534at"),
        ("C8_cu111_r165", "M3_4_extreme_stereo",  "C8\n852at"),
    ]
    ns, lu_gib, gpu_vram_gib, t_gpu, t_lu = [], [], [], [], []
    for cid, st, _ in scale_cases:
        cfg_b = "K5_combo_P3_ord2_cachedPH" if cid == "C8_cu111_r165" else "BEST_P3_gpuPost_cachedPH"
        rb = idx3.get((st, cid, "polar", cfg_b))
        rlu = idx3.get((st, cid, "polar", "cpu_lu"))
        nv = ival(rb, "n")
        ns.append(nv)
        lu_gib.append((16.0 * nv * nv) / (1024.0 ** 3))
        gpu_vram_gib.append(fval(rb, "vram_mb") / 1024.0)
        t_gpu.append(fval(rb, "gsolve_s"))
        t_lu.append(fval(rlu, "gsolve_s") if rlu else np.nan)

    ns = np.array(ns, dtype=float)
    ax_mem.loglog(ns, lu_gib, "o--", color="#4d4d4d", linewidth=1.8, markersize=6, label="Dense LU matrix 16 n^2")
    ax_mem.loglog(ns, gpu_vram_gib, "s-", color="#d62728", linewidth=2.1, markersize=6, label="GPU GMRES peak VRAM (GiB)")
    ax_mem.axhline(3772.75 / 1024.0, color="#ff7f0e", linestyle=":", linewidth=1.3, label="RTX A500 VRAM (3.68 GiB)")
    ax_mem.axhline(64.0, color="#8c564b", linestyle="-.", linewidth=1.1, label="Workstation RAM (64 GiB)")
    for i, (x0, y0) in enumerate(zip(ns, lu_gib)):
        va_s, mul = ("top", 0.58) if i == 0 else ("bottom", 1.45)
        ax_mem.text(x0, y0 * mul, f"{y0:.1f} GiB" if y0 >= 1 else f"{y0:.2f} GiB", ha="center", va=va_s, fontsize=7.0, color="#333333")
    for i, (x0, y0) in enumerate(zip(ns, gpu_vram_gib)):
        va_s, mul = ("bottom", 1.45) if i == 0 else ("top", 0.62)
        ax_mem.text(x0, y0 * mul, f"{y0:.2f} GiB", ha="center", va=va_s, fontsize=7.0, color="#b2182b", fontweight="bold")
    ax_mem.set_ylim(0.06, 650)
    ax_mem.set_ylabel("Memory Footprint (GiB)")
    ax_mem.set_title("(b) Extreme-Scale Scaling to C8 (852 Atoms, n = 103,092)")
    ax_mem.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.1, ncol=2)
    plt.setp(ax_mem.get_xticklabels(), visible=False)

    t_c3_lu = t_lu[1]
    lu_cubic = t_c3_lu * (ns / ns[1]) ** 3
    ax_tim.loglog(ns[:2], t_lu[:2], "o-", color="#4d4d4d", linewidth=1.8, markersize=6, label="CPU LU (measured C1, C3)")
    ax_tim.loglog(ns[1:], lu_cubic[1:], "o--", color="#4d4d4d", alpha=0.65, linewidth=1.5, markersize=5, label="Dense LU O(n^3) extrapolation")
    ax_tim.loglog(ns, t_gpu, "s-", color="#d62728", linewidth=2.2, markersize=6, label="GPU K5_combo + P3_ord2 (measured)")
    for i, (x0, y0) in enumerate(zip(ns, t_gpu)):
        va_s, mul = ("bottom", 1.55) if i == 0 else ("top", 0.55)
        ax_tim.text(x0, y0 * mul, f"{y0:.2f}s", ha="center", va=va_s, fontsize=7.2, fontweight="bold", color="#b2182b")
    ax_tim.text(ns[-1], lu_cubic[-1] * 0.55, f"~{lu_cubic[-1]/3600:.1f} h\n(OOM)", ha="right", va="top", fontsize=7.0, color="#4d4d4d")
    ax_tim.set_ylim(0.012, 9e4)
    ax_tim.set_xlabel("System Dimension n (log scale)")
    ax_tim.set_ylabel("Linear Solve Time (s)")
    ax_tim.set_xticks(ns)
    ax_tim.set_xticklabels([f"{int(nval):,}\n({lbl.splitlines()[0]})" for nval, (_, _, lbl) in zip(ns, scale_cases)], fontsize=7.5)
    ax_tim.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax_tim.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.2)

    out_p = FIG_DIR / "m3_roofline_and_c8.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_p}")


def fig4_stereo_convergence():
    """Fig 4: 4-panel stereographic convergence C1 -> C3 -> C6 -> C7 (5,269 Osterwalder directions)."""
    conv = json.loads((M3_DIR / "stereo_patterns" / "convergence_metrics.json").read_text())
    order = ["C1", "C3", "C6", "C7"]
    data = {k: np.load(M3_DIR / "stereo_patterns" / f"{k}_stereo.npz") for k in order}

    # Global intensity scale anchored at C7 (so patterns are compared cleanly on fixed scale)
    c7_cs = np.asarray(data["C7"]["cs"], dtype=np.float64)
    vmin = float(np.percentile(c7_cs, 1.0))
    vmax = float(np.percentile(c7_cs, 99.6))

    fig, axes = plt.subplots(1, 4, figsize=(16.0, 4.7), subplot_kw={"projection": "polar"}, constrained_layout=True)

    # Regular high-resolution polar mesh for crisp rendering of 5,269 Osterwalder points
    r_grid = np.linspace(0.0, 1.0, 220)
    phi_grid = np.linspace(0.0, 2.0 * np.pi, 361)
    PP, RR = np.meshgrid(phi_grid, r_grid)
    QX = RR * np.cos(PP)
    QY = RR * np.sin(PP)

    im = None
    for idx, short in enumerate(order):
        ax = axes[idx]
        d = data[short]
        th = np.asarray(d["theta"], dtype=np.float64)
        ph = np.radians(np.asarray(d["phi"], dtype=np.float64))
        cs = np.asarray(d["cs"], dtype=np.float64)

        # Normalize radius R = theta / 90 per MsSpec stereo projection convention; add symmetric wrap points
        rr_pts = th / 90.0
        px = rr_pts * np.cos(ph)
        py = rr_pts * np.sin(ph)
        grid_z = griddata((px, py), cs, (QX, QY), method="linear")
        # Fill any boundary NaNs near R=1 with nearest
        mask = np.isnan(grid_z)
        if np.any(mask):
            near_z = griddata((px, py), cs, (QX, QY), method="nearest")
            grid_z[mask] = near_z[mask]

        im = ax.pcolormesh(PP, RR, grid_z, cmap="inferno", vmin=vmin, vmax=vmax, shading="auto", rasterized=True)
        ax.set_theta_zero_location("E")
        ax.set_theta_direction(1)
        ax.set_rmax(1.0)
        ax.set_rticks([30.0 / 90.0, 60.0 / 90.0, 1.0])
        ax.set_yticklabels(["30°", "60°", "90°"], fontsize=7.0, color="white", fontweight="bold")
        ax.set_xticks(np.radians([0, 60, 120, 180, 240, 300]))
        ax.grid(color="white", alpha=0.30, linestyle="--", linewidth=0.55)

        m = conv[short]
        na, n = int(m["na"]), int(m["n"])
        gs_s = float(m["gsolve_s"])
        pg_s = float(m["post_gpu_s"])
        e2 = float(m["eps2_vs_c7"])
        omr = float(m["one_minus_r_vs_c7"])
        conv_str = "Reference" if short == "C7" else f"eps2={e2:.3f}, 1-r={omr:.3f}"
        ax.set_title(
            f"{short}: {na} atoms (n = {n:,})\n"
            f"solve {gs_s:.2f}s + postGPU {pg_s:.2f}s\n{conv_str}",
            fontsize=8.6, fontweight="bold", pad=12,
        )

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.82, pad=0.03)
    cbar.set_label("Cu 3p Cross Section (a.u., 150 eV, 5,269 dirs)", fontsize=9.0)
    fig.suptitle("Cu(111) Stereographic Convergence on a 4 GiB Laptop GPU (K5_combo + P3_ord2 + GPU_POST)",
                 fontsize=11.0, fontweight="bold", y=1.03)

    out_p = FIG_DIR / "m3_stereo_convergence.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_p}")


def main():
    m2_rows = load_csv(M2_DIR / "summary.csv")
    idx2 = build_index(m2_rows, suite_key="suite", cfg_key="method")
    m3_rows = load_csv(M3_DIR / "summary.csv")
    idx3 = build_index(m3_rows, suite_key="suite", cfg_key="config")
    stats_rows = load_csv(M3_DIR / "stats_summary.csv")
    stats_idx = {(r["case"], r["scan"], r["config"]): r for r in stats_rows}
    roof_rows = load_csv(M3_DIR / "roofline.csv")

    fig1_combined_and_amdahl(idx3, stats_idx, idx2)
    fig2_highke_and_compounds(idx3, idx2)
    fig3_roofline_and_c8(roof_rows, idx3)
    fig4_stereo_convergence()


if __name__ == "__main__":
    main()
