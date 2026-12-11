#!/usr/bin/env python3
"""Generate publication-quality Milestone 2 ablation figures from results/m2/summary.csv."""

from __future__ import annotations

import csv
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/mohammed/Desktop/REAL-WORK/Conv_EYE/.work/mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
M2_DIR = ROOT / "results" / "m2"
FIG_DIR = ROOT / "results" / "figures"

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


def load_rows():
    with open(M2_DIR / "summary.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    idx = {}
    for r in rows:
        idx[(r["suite"], r["case"], r["scan"], r["method"])] = r
    return rows, idx


def fval(r, key, default=np.nan):
    if r is None:
        return default
    v = r.get(key, "")
    if v in ("", None):
        return default
    return float(v)


def ival(r, key, default=0):
    if r is None:
        return default
    v = r.get(key, "")
    if v in ("", None):
        return default
    return int(float(v))


def plot_kernel_ladder(idx):
    cases = ["C1_cu111_r45", "C3_cu111_r95", "S4_cu111_rattled", "C6_cu111_r120", "C7_cu111_r140"]
    case_labels = [
        "C1 Cu(111)\n28 at",
        "C3 Cu(111)\n188 at",
        "S4 Rattled\n188 at",
        "C6 Cu(111)\n356 at",
        "C7 Cu(111)\n534 at",
    ]
    methods = [
        ("cpu_lu",        "CPU LU",        "#4d4d4d"),
        ("cpu_gmres",     "CPU GMRES",     "#8c564b"),
        ("K0",            "K0 FP64 ax",    "#7f7f7f"),
        ("K1",            "K1 Tiled Gaunt","#bcbd22"),
        ("K2",            "K2 On-the-fly", "#ff7f0e"),
        ("K3_v3",         "K3 Cached ax",  "#1f77b4"),
        ("K4_tf32",       "K4 TF32 GEMM",  "#9467bd"),
        ("K4_fp16",       "K4 FP16 GEMM",  "#c5b0d5"),
        ("K5_drop_5e3",   "K5 Drop 5e-3",  "#98df8a"),
        ("K5_drop_1e2",   "K5 Drop 1e-2",  "#2ca02c"),
        ("K5_ltrunc_1e2", "K5 L-trunc",    "#17becf"),
        ("K5_combo",      "K5 Combo",      "#d62728"),
    ]

    fig = plt.figure(figsize=(15.5, 9.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.22, wspace=0.18)
    ax1 = fig.add_subplot(gs[0, :])
    ax2 = fig.add_subplot(gs[1, 0])
    ax3 = fig.add_subplot(gs[1, 1])

    # Panel A: Solve time log scale across Suite A
    x = np.arange(len(cases))
    bw = 0.068
    offsets = (np.arange(len(methods)) - (len(methods) - 1) / 2.0) * bw
    for mi, (mkey, mlabel, col) in enumerate(methods):
        ys = []
        valid_x = []
        for ci, cid in enumerate(cases):
            r = idx.get(("A_kernel_ladder", cid, "polar", mkey))
            if r and r["status"] == "ok":
                val = fval(r, "gpu_solve_s")
                if val > 0:
                    ys.append(val)
                    valid_x.append(x[ci] + offsets[mi])
        if ys:
            ax1.bar(valid_x, ys, width=bw * 0.92, color=col, label=mlabel, edgecolor="white", linewidth=0.35, zorder=3)

    # Mark S4 cpu_gmres non-convergence
    r_s4_cg = idx.get(("A_kernel_ladder", "S4_cu111_rattled", "polar", "cpu_gmres"))
    if r_s4_cg and r_s4_cg["status"] != "ok":
        ax1.text(x[2] + offsets[1], 0.08, "CPU fail (-171)", rotation=90, ha="center", va="bottom",
                 fontsize=7.2, color="#8c564b", fontweight="bold")

    # Dynamic callouts from summary.csv
    r_c3_lu_st = idx.get(("A_kernel_ladder", "C3_cu111_r95", "stereo", "cpu_lu"))
    r_c3_k5_st = idx.get(("A_kernel_ladder", "C3_cu111_r95", "stereo", "K5_combo"))
    r_c6_cg = idx.get(("A_kernel_ladder", "C6_cu111_r120", "polar", "cpu_gmres"))
    r_c6_k5 = idx.get(("A_kernel_ladder", "C6_cu111_r120", "polar", "K5_combo"))
    r_c7_k3 = idx.get(("A_kernel_ladder", "C7_cu111_r140", "polar", "K3_v3"))
    r_c7_k5 = idx.get(("A_kernel_ladder", "C7_cu111_r140", "polar", "K5_drop_1e2"))
    sp_c3_st = fval(r_c3_lu_st, "gpu_solve_s") / fval(r_c3_k5_st, "gpu_solve_s")
    sp_c6 = fval(r_c6_cg, "gpu_solve_s") / fval(r_c6_k5, "gpu_solve_s")
    sp_c7 = fval(r_c7_k3, "gpu_solve_s") / fval(r_c7_k5, "gpu_solve_s")

    ax1.annotate(
        f"C3 Stereo K5 Combo: {fval(r_c3_k5_st, 'gpu_solve_s'):.3f}s\n({sp_c3_st:.0f}x vs CPU LU {fval(r_c3_lu_st, 'gpu_solve_s'):.1f}s)",
        xy=(x[1] + offsets[-1], fval(idx[("A_kernel_ladder", "C3_cu111_r95", "polar", "K5_combo")], "gpu_solve_s")),
        xytext=(x[1] + 0.16, 18.0),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.0),
        fontsize=8.0, fontweight="bold", color="#b2182b",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fff5f5", ec="#d62728", lw=0.7),
    )
    ax1.annotate(
        f"C6 K5 Combo: {fval(r_c6_k5, 'gpu_solve_s'):.3f}s\n({sp_c6:.0f}x vs CPU GMRES)",
        xy=(x[3] + offsets[-1], fval(r_c6_k5, "gpu_solve_s")),
        xytext=(x[3] + 0.04, 65.0),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.0),
        fontsize=8.0, fontweight="bold", color="#b2182b",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fff5f5", ec="#d62728", lw=0.7),
    )
    ax1.annotate(
        f"C7 (534 at, n=64,614)\nK5 Drop 1e-2: {fval(r_c7_k5, 'gpu_solve_s'):.2f}s ({sp_c7:.2f}x vs K3)",
        xy=(x[4] + offsets[9], fval(r_c7_k5, "gpu_solve_s")),
        xytext=(x[4] - 0.25, 18.0),
        arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.0),
        fontsize=8.0, fontweight="bold", color="#1b7837",
        bbox=dict(boxstyle="round,pad=0.25", fc="#f4fbf4", ec="#2ca02c", lw=0.7),
    )

    ax1.set_yscale("log")
    ax1.set_ylim(0.05, 1600)
    ax1.set_xticks(x)
    ax1.set_xticklabels(case_labels)
    ax1.set_ylabel("Linear Solve Time (s, log scale)")
    ax1.set_title("A. Suite A Kernel Ladder: Solve Time Across Cluster Sizes & Rattled Disorder (tol = 1e-3)")
    ax1.legend(ncol=6, loc="upper center", frameon=True, framealpha=0.95)

    # Panel B: Stacked solve breakdown (matvec, precond, ortho) for K3_v3 vs K4_tf32 vs K5_combo vs K5_drop_1e2
    bd_cases = ["C3_cu111_r95", "S4_cu111_rattled", "C6_cu111_r120", "C7_cu111_r140"]
    bd_short = ["C3", "S4", "C6", "C7"]
    bd_methods = [("K3_v3", "K3"), ("K4_tf32", "K4\nTF32"), ("K5_combo", "K5\nCombo"), ("K5_drop_1e2", "K5\nDrop")]
    bx, xlabs = [], []
    mvs, pcs, ors = [], [], []
    pos = 0.0
    for ci, cid in enumerate(bd_cases):
        for mkey, mshort in bd_methods:
            r = idx.get(("A_kernel_ladder", cid, "polar", mkey))
            bx.append(pos)
            xlabs.append(f"{bd_short[ci]}\n{mshort}")
            mvs.append(fval(r, "gpu_matvec_s", 0.0))
            pcs.append(fval(r, "gpu_precond_s", 0.0))
            ors.append(fval(r, "gpu_ortho_s", 0.0))
            pos += 1.0
        pos += 0.6
    bx = np.asarray(bx)
    mvs, pcs, ors = np.asarray(mvs), np.asarray(pcs), np.asarray(ors)
    ax2.bar(bx, mvs, width=0.75, color="#1f77b4", label="Matvec (A x)")
    ax2.bar(bx, pcs, bottom=mvs, width=0.75, color="#ff7f0e", label="Preconditioner (M^-1)")
    ax2.bar(bx, ors, bottom=mvs + pcs, width=0.75, color="#2ca02c", label="Reorthogonalization")
    ax2.set_xticks(bx)
    ax2.set_xticklabels(xlabs, fontsize=7.0)
    ax2.set_ylabel("GPU Kernel Phase Time (s)")
    ax2.set_title("B. GPU Solve Phase Breakdown (Matvec vs Precond vs Ortho)")
    ax2.legend(loc="upper left", frameon=True)

    # Panel C: eps_2 accuracy vs 1e-3 budget across Suite A (polar + stereo)
    acc_cases = [
        ("C1_cu111_r45", "polar", "C1"),
        ("C3_cu111_r95", "polar", "C3"),
        ("C3_cu111_r95", "stereo", "C3 stereo"),
        ("S4_cu111_rattled", "polar", "S4 rat"),
        ("C6_cu111_r120", "polar", "C6"),
        ("C6_cu111_r120", "stereo", "C6 stereo"),
        ("C7_cu111_r140", "polar", "C7"),
    ]
    acc_methods = [m for m in methods[2:]]  # K0..K5_combo
    ax3.axhline(1e-3, color="#d62728", linestyle="--", linewidth=1.3, label="Accuracy gate eps_2 = 1e-3", zorder=2)
    xa = np.arange(len(acc_cases))
    for mi, (mkey, mlabel, col) in enumerate(acc_methods):
        xs, ys = [], []
        off = (mi - (len(acc_methods) - 1) / 2.0) * 0.06
        for ci, (cid, sc, _) in enumerate(acc_cases):
            r = idx.get(("A_kernel_ladder", cid, sc, mkey))
            if r and r["status"] == "ok" and r["eps_2"] != "":
                xs.append(xa[ci] + off)
                ys.append(fval(r, "eps_2") * 1e4)
        if ys:
            ax3.scatter(xs, np.asarray(ys) / 1e4, s=36, color=col, edgecolors="black", linewidths=0.4, zorder=4)
    ax3.set_yscale("log")
    ax3.set_ylim(1e-4, 2e-3)
    ax3.set_xticks(xa)
    ax3.set_xticklabels([c[2] for c in acc_cases])
    ax3.set_ylabel("Relative L2 Cross-Section Error (eps_2)")
    ax3.set_title("C. End-to-End Physics Accuracy vs Same-Build Reference (all < 1e-3)")
    ax3.legend(loc="upper right", frameon=True)

    out_path = FIG_DIR / "m2_kernel_ladder.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def plot_precond_showdown(idx):
    cases = [
        ("S1_w110_e6_r80",   "S1 W(110)\n6 eV (82 at)"),
        ("S2_ir111_e26_r90", "S2 Ir(111)\n26 eV (119 at)"),
        ("S3_rh111_e27_r90", "S3 Rh(111)\n27 eV (131 at)"),
        ("C3_cu111_r95",     "C3 Cu(111)\n150 eV (188 at)"),
        ("C6_cu111_r120",    "C6 Cu(111)\n150 eV (356 at)"),
    ]
    preconds = [
        ("P0_none",     "P0 None (r=6)",   "#7f7f7f"),
        ("P0_r12",      "P0 None (r=12)",  "#bcbd22"),
        ("P1_tree_gpu", "P1 Tree GPU",     "#1f77b4"),
        ("P2_k2",       "P2 Block K=2",    "#ffbb78"),
        ("P2_k4",       "P2 Block K=4",    "#ff7f0e"),
        ("P2_core8",    "P2 Core8+K=4",    "#d62728"),
        ("P3_ord1",     "P3 Poly ord=1",   "#2ca02c"),
        ("P3_ord2",     "P3 Poly ord=2",   "#9467bd"),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(13.5, 11.0), constrained_layout=True)
    ax_it, ax_tm, ax_e2 = axes
    x = np.arange(len(cases))
    bw = 0.095
    offs = (np.arange(len(preconds)) - (len(preconds) - 1) / 2.0) * bw

    # Panel A: Iterations
    for pi, (pkey, plab, col) in enumerate(preconds):
        for ci, (cid, _) in enumerate(cases):
            r = idx.get(("B_precond_showdown", cid, "polar", pkey))
            if r is None:
                continue
            xp = x[ci] + offs[pi]
            if r["status"] == "ok":
                it = ival(r, "iters_max")
                ax_it.bar(xp, it, width=bw * 0.9, color=col, edgecolor="white", linewidth=0.35,
                          label=plab if ci == 0 else None, zorder=3)
                ax_it.text(xp, it + 1.5, str(it), ha="center", va="bottom", fontsize=6.8)
            else:
                ax_it.bar(xp, 120, width=bw * 0.9, color=col, alpha=0.35, hatch="///",
                          edgecolor=col, linewidth=0.8, label=plab if ci == 0 else None, zorder=3)
                ax_it.text(xp, 121.5, "DNC", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#6a1b9a")

    ax_it.set_ylim(0, 152)
    ax_it.set_xticks(x)
    ax_it.set_xticklabels([c[1] for c in cases])
    ax_it.set_ylabel("Max GMRES Iterations")
    ax_it.set_title("A. Suite B Convergence: Strong Low-KE Scatterers vs Moderate-KE Crystal (cap = 120, tol = 1e-3)")
    ax_it.legend(ncol=4, loc="upper right", frameon=True, framealpha=0.95)

    # Panel B: GPU Solve Time + Crossover annotation
    for pi, (pkey, plab, col) in enumerate(preconds):
        for ci, (cid, _) in enumerate(cases):
            r = idx.get(("B_precond_showdown", cid, "polar", pkey))
            if r and r["status"] == "ok":
                sl = fval(r, "gpu_solve_s")
                xp = x[ci] + offs[pi]
                ax_tm.bar(xp, sl, width=bw * 0.9, color=col, edgecolor="white", linewidth=0.35, zorder=3)

    # Callouts showing physical crossover
    r_s2_p2 = idx[("B_precond_showdown", "S2_ir111_e26_r90", "polar", "P2_core8")]
    r_s2_p1 = idx[("B_precond_showdown", "S2_ir111_e26_r90", "polar", "P1_tree_gpu")]
    r_c6_p3 = idx[("B_precond_showdown", "C6_cu111_r120", "polar", "P3_ord2")]
    r_c6_p1 = idx[("B_precond_showdown", "C6_cu111_r120", "polar", "P1_tree_gpu")]
    ax_tm.annotate(
        f"Strong low-KE winner:\nP2 Core8 {fval(r_s2_p2, 'gpu_solve_s'):.3f}s vs P1 {fval(r_s2_p1, 'gpu_solve_s'):.3f}s",
        xy=(x[1] + offs[5], fval(r_s2_p2, "gpu_solve_s")),
        xytext=(x[1] - 0.15, 0.72),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.0),
        fontsize=8.0, fontweight="bold", color="#b2182b",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fff5f5", ec="#d62728", lw=0.7),
    )
    ax_tm.annotate(
        f"Moderate-KE winner:\nP3 Poly ord=2 {fval(r_c6_p3, 'gpu_solve_s'):.3f}s ({fval(r_c6_p1, 'gpu_solve_s') / fval(r_c6_p3, 'gpu_solve_s'):.2f}x vs P1)",
        xy=(x[4] + offs[7], fval(r_c6_p3, "gpu_solve_s")),
        xytext=(x[3] - 0.48, 0.98),
        arrowprops=dict(arrowstyle="->", color="#6a1b9a", lw=1.0),
        fontsize=8.0, fontweight="bold", color="#4a148c",
        bbox=dict(boxstyle="round,pad=0.25", fc="#f8f2fc", ec="#9467bd", lw=0.7),
    )
    ax_tm.set_ylim(0, 1.42)
    ax_tm.set_xticks(x)
    ax_tm.set_xticklabels([c[1] for c in cases])
    ax_tm.set_ylabel("GPU Solve Time (s)")
    ax_tm.set_title("B. GPU Solve Time: Block Core8 Leads Low-KE Strong Scattering; Poly-Near Leads 150 eV Clusters")

    # Panel C: Accuracy eps_2 across Suite B
    ax_e2.axhline(1e-3, color="#d62728", linestyle="--", linewidth=1.2, label="tol=1e-3 guideline (1e-3)")
    for pi, (pkey, plab, col) in enumerate(preconds):
        for ci, (cid, _) in enumerate(cases):
            r = idx.get(("B_precond_showdown", cid, "polar", pkey))
            if r and r["status"] == "ok" and r["eps_2"] != "":
                xp = x[ci] + offs[pi]
                ax_e2.scatter([xp], [fval(r, "eps_2")], s=42, color=col, edgecolors="black", linewidths=0.4, zorder=4)
    ax_e2.annotate(
        "S1 (6 eV): high cond(A) amplifies\ntol=1e-3 -> ~2e-3; drops <2.9e-4 at tol=2e-4",
        xy=(x[0] + offs[1], fval(idx[("B_precond_showdown", "S1_w110_e6_r80", "polar", "P0_r12")], "eps_2")),
        xytext=(x[0] + 0.55, 1.55e-3),
        arrowprops=dict(arrowstyle="->", color="#444444", lw=0.9),
        fontsize=7.8, bbox=dict(boxstyle="round,pad=0.22", fc="#f7f7f7", ec="#888888", lw=0.6),
    )
    ax_e2.set_yscale("log")
    ax_e2.set_ylim(1.5e-4, 4.0e-3)
    ax_e2.set_xticks(x)
    ax_e2.set_xticklabels([c[1] for c in cases])
    ax_e2.set_ylabel("Relative L2 Error (eps_2)")
    ax_e2.set_title("C. Suite B Cross-Section Accuracy vs Reference")
    ax_e2.legend(loc="upper right", frameon=True)

    out_path = FIG_DIR / "m2_precond_showdown.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def plot_subspace_and_c7(idx):
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.8), constrained_layout=True)
    ax_blk, ax_grp, ax_ws, ax_c7 = axes.flat

    # Panel A: Block GMRES (BLOCK=0 vs BLOCK=1)
    b_cases = ["C1_cu111_r45", "C3_cu111_r95", "C5_w110_r65", "S2_ir111_e26_r90"]
    b_labels = ["C1 (6 RHS)", "C3 (6 RHS)", "C5 (14 RHS)", "S2 (14 RHS)"]
    xb = np.arange(len(b_cases))
    w = 0.34
    nmv_off = [ival(idx[("C_subspace_graph_ws", c, "polar", "block_off")], "n_matvec") for c in b_cases]
    nmv_on  = [ival(idx[("C_subspace_graph_ws", c, "polar", "block_on")], "n_matvec") for c in b_cases]
    sl_off  = [fval(idx[("C_subspace_graph_ws", c, "polar", "block_off")], "gpu_solve_s") for c in b_cases]
    sl_on   = [fval(idx[("C_subspace_graph_ws", c, "polar", "block_on")], "gpu_solve_s") for c in b_cases]
    ax_blk.bar(xb - w / 2, nmv_off, width=w, color="#7f7f7f", label="Standard Restarted (BLOCK=0)")
    ax_blk.bar(xb + w / 2, nmv_on, width=w, color="#1f77b4", label="Block GMRES + Deflation (BLOCK=1)")
    for i in range(len(b_cases)):
        ax_blk.text(xb[i] - w / 2, nmv_off[i] + 0.6, f"{nmv_off[i]}\n({sl_off[i]:.3f}s)", ha="center", va="bottom", fontsize=7.0)
        ax_blk.text(xb[i] + w / 2, nmv_on[i] + 0.6, f"{nmv_on[i]}\n({sl_on[i]:.3f}s)", ha="center", va="bottom", fontsize=7.0, color="#0b559f", fontweight="bold")
    ax_blk.set_ylim(0, max(nmv_off) * 1.28)
    ax_blk.set_xticks(xb)
    ax_blk.set_xticklabels(b_labels)
    ax_blk.set_ylabel("Total Matvec Actions (n_matvec)")
    ax_blk.set_title("A. Block GMRES + Active-RHS Deflation (Fewer Matvecs vs QR Overhead)")

    ax_blk.legend(loc="upper left", frameon=True)

    # Panel B: CUDA Graphs (GRAPH=0 vs GRAPH=1)
    g_items = [
        ("C1_cu111_r45", "graph_tree_off", "graph_tree_on", "C1\nTree"),
        ("C2_cu111_r75", "graph_tree_off", "graph_tree_on", "C2\nTree"),
        ("C2_cu111_r75", "graph_blk4_off", "graph_blk4_on", "C2\nBlk K=4"),
        ("C5_w110_r65",  "graph_tree_off", "graph_tree_on", "C5\nTree"),
    ]
    xg = np.arange(len(g_items))
    goff = [fval(idx[("C_subspace_graph_ws", c, "polar", mo)], "gpu_solve_s") for c, mo, mn, _ in g_items]
    gon  = [fval(idx[("C_subspace_graph_ws", c, "polar", mn)], "gpu_solve_s") for c, mo, mn, _ in g_items]
    ax_grp.bar(xg - w / 2, goff, width=w, color="#9e9e9e", label="Eager Launch (GRAPH=0)")
    ax_grp.bar(xg + w / 2, gon,  width=w, color="#2ca02c", label="CUDA Graph Cycle Replay (GRAPH=1)")
    for i in range(len(g_items)):
        ax_grp.text(xg[i] - w / 2, goff[i] + 0.004, f"{goff[i]:.4f}s", ha="center", va="bottom", fontsize=7.2)
        ax_grp.text(xg[i] + w / 2, gon[i] + 0.004, f"{gon[i]:.4f}s", ha="center", va="bottom", fontsize=7.2, color="#1b7837")
    ax_grp.set_ylim(0, max(max(goff), max(gon)) * 1.24)
    ax_grp.set_xticks(xg)
    ax_grp.set_xticklabels([x[3] for x in g_items])
    ax_grp.set_ylabel("GPU Solve Time (s)")
    ax_grp.set_title("B. CUDA Graphs Across Tree & Block-3D Loops (Exact Bitwise Parity)")
    ax_grp.legend(loc="upper right", frameon=True)

    # Panel C: 5-energy Warm-Start sweep on C2_cu111_r75
    energies = [150, 152, 154, 156, 158]
    it_off = [ival(idx[("C_subspace_graph_ws", "C2_cu111_r75", f"polar_e{e}", "ws_off")], "iters_max") for e in energies]
    it_on  = [ival(idx[("C_subspace_graph_ws", "C2_cu111_r75", f"polar_e{e}", "ws_on")], "iters_max") for e in energies]
    sl_w_off = [fval(idx[("C_subspace_graph_ws", "C2_cu111_r75", f"polar_e{e}", "ws_off")], "gpu_solve_s") for e in energies]
    sl_w_on  = [fval(idx[("C_subspace_graph_ws", "C2_cu111_r75", f"polar_e{e}", "ws_on")], "gpu_solve_s") for e in energies]
    tot_off = fval(idx[("C_subspace_graph_ws", "C2_cu111_r75", "polar_e150_158", "ws_off")], "gpu_solve_s")
    tot_on  = fval(idx[("C_subspace_graph_ws", "C2_cu111_r75", "polar_e150_158", "ws_on")], "gpu_solve_s")
    tot_lu  = fval(idx[("C_subspace_graph_ws", "C2_cu111_r75", "polar_e150_158", "cpu_lu")], "gpu_solve_s")

    ax_ws.plot(energies, it_off, "o--", color="#7f7f7f", linewidth=1.8, markersize=7, label=f"Cold Restart (sum={sum(it_off)} it, {tot_off:.3f}s)")
    ax_ws.plot(energies, it_on,  "s-",  color="#d62728", linewidth=2.2, markersize=7, label=f"Warm-Start Mapped (sum={sum(it_on)} it, {tot_on:.3f}s)")
    for e, iof, ion, sof, son in zip(energies, it_off, it_on, sl_w_off, sl_w_on):
        ax_ws.text(e, iof + 0.55, f"{iof}\n({sof:.3f}s)", ha="center", va="bottom", fontsize=7.0, color="#555555")
        ax_ws.text(e, ion - 0.8,  f"{ion}\n({son:.3f}s)", ha="center", va="top", fontsize=7.0, color="#b2182b", fontweight="bold")
    ax_ws.set_ylim(5, 19.5)
    ax_ws.set_xticks(energies)
    ax_ws.set_xlabel("Kinetic Energy (eV)")
    ax_ws.set_ylabel("GMRES Iterations per Energy")
    ax_ws.set_title(f"C. Energy-Scan Warm-Start (C2 Cu(111): {100*(1-sum(it_on)/sum(it_off)):.0f}% Fewer Iters, {tot_lu/tot_on:.0f}x vs CPU LU)")
    ax_ws.legend(loc="lower left", frameon=True)

    # Panel D: Scaling up to C7 (534 atoms, n=64,614) + Memory comparison
    sc_cases = ["C1_cu111_r45", "C3_cu111_r95", "C6_cu111_r120", "C7_cu111_r140"]
    sc_ns = [ival(idx[("A_kernel_ladder", c, "polar", "K3_v3")], "n") for c in sc_cases]
    sc_nat = [ival(idx[("A_kernel_ladder", c, "polar", "K3_v3")], "natoms") for c in sc_cases]
    t_lu = [fval(idx.get(("A_kernel_ladder", c, "polar", "cpu_lu")), "gpu_solve_s") for c in sc_cases]
    t_cg = [fval(idx.get(("A_kernel_ladder", c, "polar", "cpu_gmres")), "gpu_solve_s") for c in sc_cases]
    t_k3 = [fval(idx[("A_kernel_ladder", c, "polar", "K3_v3")], "gpu_solve_s") for c in sc_cases]
    t_k5 = [fval(idx[("A_kernel_ladder", c, "polar", "K5_combo")], "gpu_solve_s") for c in sc_cases]
    vram_mib = [fval(idx[("A_kernel_ladder", c, "polar", "K5_combo")], "gpu_vram_info_mib") for c in sc_cases]
    dense_gb = [16.0 * (n ** 2) / (1024.0 ** 3) for n in sc_ns]

    xs = np.arange(len(sc_cases))
    ax_c7.plot(xs, t_lu, "D--", color="#4d4d4d", linewidth=1.6, label="CPU Dense LU (solve)")
    ax_c7.plot(xs, t_cg, "^:",  color="#8c564b", linewidth=1.6, label="CPU GMRES (solve)")
    ax_c7.plot(xs, t_k3, "o-",  color="#1f77b4", linewidth=2.0, label="GPU K3 Cached Axial")
    ax_c7.plot(xs, t_k5, "s-",  color="#d62728", linewidth=2.2, label="GPU K5 Combo Pruned")
    for i, (n, nat, vm, dg) in enumerate(zip(sc_ns, sc_nat, vram_mib, dense_gb)):
        ax_c7.text(xs[i], t_k5[i] * 0.52, f"{t_k5[i]:.2f}s\n{vm/1024:.2f} GiB\n(LU: {dg:.1f} GiB)",
                   ha="center", va="top", fontsize=6.9, fontweight="bold", color="#b2182b")
        if not np.isnan(t_cg[i]):
            ax_c7.text(xs[i], t_cg[i] * 1.25, f"{t_cg[i]:.1f}s", ha="center", va="bottom", fontsize=7.0, color="#8c564b")
        if not np.isnan(t_lu[i]):
            ax_c7.text(xs[i], t_lu[i] * 1.25, f"{t_lu[i]:.1f}s", ha="center", va="bottom", fontsize=7.0, color="#4d4d4d")

    ax_c7.set_yscale("log")
    ax_c7.set_xlim(-0.42, 3.42)
    ax_c7.set_ylim(0.008, 800)
    ax_c7.set_xticks(xs)
    ax_c7.set_xticklabels([f"{c.split('_')[0]}\n{na}at\nn={n:,}" for c, na, n in zip(sc_cases, sc_nat, sc_ns)], fontsize=7.8)
    ax_c7.set_ylabel("Solve Time (s, log scale)")
    ax_c7.set_title("D. Scaling to C7 (534 at, n=64,614) & Matrix-Free Memory Footprint")
    ax_c7.legend(loc="upper left", frameon=True, fontsize=7.5)

    out_path = FIG_DIR / "m2_subspace_and_c7.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _, idx = load_rows()
    plot_kernel_ladder(idx)
    plot_precond_showdown(idx)
    plot_subspace_and_c7(idx)


if __name__ == "__main__":
    main()
