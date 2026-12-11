#!/usr/bin/env python3
"""Generate publication-quality pilot figures for Milestone 1 GPU GMRES benchmarks."""

from __future__ import annotations

import csv
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/mohammed/Desktop/REAL-WORK/Conv_EYE/.work/mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ase.data import covalent_radii
from ase.data.colors import jmol_colors
from ase.visualize.plot import plot_atoms

BENCH_DIR = Path(__file__).resolve().parent
ROOT = BENCH_DIR.parent
PILOT_DIR = ROOT / "results" / "pilot"
FIG_DIR = ROOT / "results" / "figures"

sys.path.insert(0, str(BENCH_DIR))
from pilot_bench import CASES, build_cluster  # noqa: E402

PHI_AXIS = np.linspace(0.0, 360.0, 181)


def _metrics(y: np.ndarray, y_ref: np.ndarray) -> tuple[float, float, float]:
    diff = y - y_ref
    eps2 = float(np.linalg.norm(diff) / np.linalg.norm(y_ref))
    maxd = float(np.max(np.abs(diff)) / np.max(np.abs(y_ref)))
    yc = y - y.mean()
    rc = y_ref - y_ref.mean()
    denom = float(np.linalg.norm(yc) * np.linalg.norm(rc))
    r = float(np.dot(yc, rc) / denom) if denom > 0 else 1.0
    return eps2, maxd, 1.0 - r


def load_summary() -> list[dict]:
    rows = []
    with open(PILOT_DIR / "summary.csv", newline="") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def load_npz(case_id: str, scan: str, method: str) -> dict[str, np.ndarray]:
    path = PILOT_DIR / case_id / scan / method / "result.npz"
    with np.load(path) as d:
        return {k: d[k].copy() for k in d.files}


def ring_grid(th: np.ndarray, ph: np.ndarray, cs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    thetas = np.unique(th)
    grid = np.empty((len(thetas), len(PHI_AXIS)), dtype=float)
    for j, t in enumerate(thetas):
        m = th == t
        p, c = ph[m], cs[m]
        order = np.argsort(p)
        p, c = p[order], c[order]
        xp = np.concatenate([p - 360.0, p, p + 360.0])
        fp = np.tile(c, 3)
        grid[j] = np.interp(PHI_AXIS, xp, fp)
    return thetas, grid


def style_polar_map(ax: plt.Axes, title: str, fontsize: int = 9) -> None:
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_rlim(0.0, np.tan(np.radians(45.0)))
    ax.set_yticks(np.tan(np.radians(np.arange(0, 91, 30) / 2.0)))
    ax.set_yticklabels(["", "30°", "60°", "90°"], fontsize=7, color="#dcdcdc")
    ax.set_xticks(np.radians([0, 90, 180, 270]))
    ax.set_xticklabels(["0°", "90°", "180°", "270°"], fontsize=7)
    ax.tick_params(axis="x", pad=2)
    ax.grid(color="white", alpha=0.35, linewidth=0.5, linestyle=":")
    ax.set_title(title, fontsize=fontsize, pad=10)


def plot_polar_overlay(rows: list[dict]) -> Path:
    selected = [
        ("C1_cu111_r45", "Cu(111) R=4.5 Å, 150 eV, 3p (28 at, n=3,411)"),
        ("C3_cu111_r95", "Cu(111) R=9.5 Å, 150 eV, 3p (188 at, n=22,748)"),
        ("C4_si001_r95", "Si(001) R=9.5 Å, 150 eV, 2p (94 at, n=10,324)"),
        ("C5_w110_r65", "W(110) R=6.5 Å, 100 eV, 4f (42 at, n=4,200)"),
    ]

    fig = plt.figure(figsize=(13.5, 9.2), dpi=200)
    outer = fig.add_gridspec(2, 2, wspace=0.24, hspace=0.32, left=0.07, right=0.97, top=0.90, bottom=0.07)

    for idx, (cid, subtitle) in enumerate(selected):
        inner = outer[idx // 2, idx % 2].subgridspec(2, 1, height_ratios=[2.1, 1.15], hspace=0.08)
        ax_top = fig.add_subplot(inner[0, 0])
        ax_bot = fig.add_subplot(inner[1, 0], sharex=ax_top)

        lu = load_npz(cid, "polar", "cpu_lu")
        cg = load_npz(cid, "polar", "cpu_gmres")
        gg = load_npz(cid, "polar", "gpu_k3_axial_tree")

        th = lu["theta"]
        y_lu = lu["cross_section"]
        y_cg = cg["cross_section"]
        y_gg = gg["cross_section"]
        scale = float(np.max(np.abs(y_lu)))

        d_cg = (y_cg - y_lu) / scale
        d_gg = (y_gg - y_lu) / scale
        eps_cg, max_cg, _ = _metrics(y_cg, y_lu)
        eps_gg, max_gg, _ = _metrics(y_gg, y_lu)

        ax_top.plot(th, y_lu / scale, color="#111111", lw=1.8, label="CPU Dense LU (ref)")
        ax_top.plot(th, y_cg / scale, color="#1f77b4", lw=1.3, ls="--", label="CPU Tree-GMRES")
        ax_top.plot(th, y_gg / scale, color="#d62728", lw=1.2, ls=":", label="GPU K3 Axial Tree-GMRES")
        ax_top.set_title(subtitle, fontsize=10, fontweight="bold", pad=6)
        ax_top.set_ylabel(r"$I / \max|I_{\mathrm{LU}}|$", fontsize=9)
        ax_top.set_xlim(-90.0, 90.0)
        ax_top.set_ylim(-0.04, 1.12)
        ax_top.grid(True, alpha=0.25, lw=0.6)
        plt.setp(ax_top.get_xticklabels(), visible=False)
        if idx == 0:
            ax_top.legend(loc="upper right", fontsize=8, frameon=True, framealpha=0.92)

        ax_bot.plot(th, d_cg, color="#1f77b4", lw=1.1, ls="-", label=f"CPU GMRES: ε₂={eps_cg:.2e}, max|d|={max_cg:.2e}")
        ax_bot.plot(th, d_gg, color="#d62728", lw=1.1, ls="--", label=f"GPU K3: ε₂={eps_gg:.2e}, max|d|={max_gg:.2e}")
        ax_bot.axhline(0.0, color="#666666", lw=0.7)
        ax_bot.axhline(1e-3, color="#999999", lw=0.6, ls=":")
        ax_bot.axhline(-1e-3, color="#999999", lw=0.6, ls=":")
        ax_bot.set_yscale("symlog", linthresh=1e-4)
        ax_bot.set_ylim(-3e-3, 3e-3)
        ax_bot.set_yticks([-1e-3, -1e-4, 0.0, 1e-4, 1e-3])
        ax_bot.set_ylabel("signed d", fontsize=9)
        ax_bot.set_xticks(np.arange(-90, 91, 30))
        ax_bot.set_xlabel(r"Polar angle $\theta$ (deg)", fontsize=9)
        ax_bot.grid(True, alpha=0.25, lw=0.6)
        ax_bot.legend(loc="lower right", fontsize=7.5, frameon=True, framealpha=0.92)

    fig.suptitle(
        "Milestone 1 Polar PED Accuracy Validation (−90° to +89°, τ = 10⁻², restart = 6)",
        fontsize=12.5,
        fontweight="bold",
        y=0.96,
    )
    out = FIG_DIR / "pilot_polar_overlay.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_stereo_maps() -> Path:
    case_by_id = {c["id"]: c for c in CASES}
    configs = [
        ("C1_cu111_r45", "cpu_lu", "CPU Dense LU (ref)", "gpu_k3_axial_tree", "GPU K3 Tree-GMRES"),
        ("C3_cu111_r95", "cpu_lu", "CPU Dense LU (ref)", "gpu_k3_axial_tree", "GPU K3 Tree-GMRES"),
        ("C6_cu111_r120", "gpu_k3_axial_tree_tol4", "GPU K3 Tree (τ=10⁻⁴ ref)", "gpu_k3_axial_tree", "GPU K3 Tree (τ=10⁻²)"),
    ]

    fig = plt.figure(figsize=(19.5, 11.4), dpi=200)
    gs = fig.add_gridspec(
        3,
        6,
        width_ratios=[1.0, 1.0, 0.055, 1.0, 0.055, 1.65],
        wspace=0.28,
        hspace=0.44,
        left=0.04,
        right=0.98,
        top=0.865,
        bottom=0.04,
    )

    for row, (cid, ref_m, ref_lbl, test_m, test_lbl) in enumerate(configs):
        ref = load_npz(cid, "stereo", ref_m)
        tst = load_npz(cid, "stereo", test_m)
        th, ph = ref["theta"], ref["phi"]
        y_ref, y_tst = ref["cross_section"], tst["cross_section"]

        eps2, maxd, one_minus_r = _metrics(y_tst, y_ref)
        d_raw = np.abs(y_tst - y_ref) / float(np.max(np.abs(y_ref)))

        thetas, g_ref = ring_grid(th, ph, y_ref)
        _, g_tst = ring_grid(th, ph, y_tst)
        _, g_dif = ring_grid(th, ph, d_raw)
        R = np.tan(np.radians(thetas / 2.0))
        PHI_M, R_M = np.meshgrid(np.radians(PHI_AXIS), R)

        vmin = min(float(g_ref.min()), float(g_tst.min()))
        vmax = max(float(g_ref.max()), float(g_tst.max()))

        ax0 = fig.add_subplot(gs[row, 0], projection="polar")
        ax1 = fig.add_subplot(gs[row, 1], projection="polar")
        cax_i = fig.add_subplot(gs[row, 2])
        ax2 = fig.add_subplot(gs[row, 3], projection="polar")
        cax_d = fig.add_subplot(gs[row, 4])

        m0 = ax0.pcolormesh(PHI_M, R_M, g_ref, shading="gouraud", cmap="gray", vmin=vmin, vmax=vmax)
        ax1.pcolormesh(PHI_M, R_M, g_tst, shading="gouraud", cmap="gray", vmin=vmin, vmax=vmax)
        style_polar_map(ax0, f"{cid}: {ref_lbl}", fontsize=9)
        style_polar_map(ax1, f"{test_lbl}", fontsize=9)

        cbi = fig.colorbar(m0, cax=cax_i)
        cbi.ax.tick_params(labelsize=7.5)
        cbi.set_label("cross section (arb.)", fontsize=8)

        dmax = max(float(d_raw.max()), 1e-6)
        m2 = ax2.pcolormesh(PHI_M, R_M, g_dif, shading="gouraud", cmap="magma", vmin=0.0, vmax=dmax)
        style_polar_map(
            ax2,
            f"|d| (raw {len(y_ref)} pts)\nε₂={eps2:.2e}, max|d|={maxd:.2e}, 1−r={one_minus_r:.2e}",
            fontsize=8.5,
        )
        cbd = fig.colorbar(m2, cax=cax_d)
        cbd.ax.tick_params(labelsize=7.5)
        cbd.set_label("|I − I_ref| / max|I_ref|", fontsize=8)

        # ASE cluster top + side sub-panels inside the last column
        cl_sub = gs[row, 5].subgridspec(1, 2, wspace=0.08)
        atoms = build_cluster(case_by_id[cid])
        cols = [tuple(jmol_colors[z]) for z in atoms.numbers]
        cols[atoms.absorber] = (1.0, 0.0, 1.0)
        rad = [0.55 * covalent_radii[z] for z in atoms.numbers]

        for j, (rot, view_lbl) in enumerate([("", "top (along z)"), ("-90x", "side")]):
            axc = fig.add_subplot(cl_sub[0, j])
            plot_atoms(atoms, axc, rotation=rot, radii=rad, colors=cols, show_unit_cell=0)
            axc.set_aspect("equal")
            axc.axis("off")
            if j == 0:
                axc.set_title(f"{len(atoms)} atoms\n{view_lbl}", fontsize=8.5)
            else:
                axc.set_title(f"R={case_by_id[cid]['radius_A']} Å\n{view_lbl}", fontsize=8.5)

    fig.suptitle(
        "Stereographic PED Maps (5,269 Native Osterwalder Directions, Gouraud Polar Grid) & Cu(111) Clusters (Emitter in Magenta)",
        fontsize=12.5,
        fontweight="bold",
        y=0.968,
    )
    out = FIG_DIR / "pilot_stereo_maps.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_performance(rows: list[dict]) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2), dpi=200)
    plt.subplots_adjust(wspace=0.28, hspace=0.33, left=0.07, right=0.97, top=0.91, bottom=0.08)
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    polar = [r for r in rows if r["scan"] == "polar"]
    by_case_scan = {(r["case"], r["scan"], r["method"]): r for r in rows}

    # --- Panel (a): Wall time vs matrix order n ---
    method_styles = [
        ("cpu_lu", "CPU Dense LU", "#111111", "o", "-"),
        ("cpu_gmres", "CPU Tree-GMRES (8T)", "#1f77b4", "s", "-"),
        ("gpu_k0_fp64_tree", "GPU K0 FP64 Axial Tree", "#9467bd", "^", "--"),
        ("gpu_k1_gaunt_tree", "GPU K1 Gaunt Tree", "#8c564b", "v", "--"),
        ("gpu_k3_axial_tree", "GPU K3 Axial Tree", "#d62728", "D", "-"),
        ("gpu_k3_axial_notree", "GPU K3 Axial No-Tree", "#2ca02c", "P", "-."),
    ]
    cu_cases = ["C1_cu111_r45", "C2_cu111_r75", "C3_cu111_r95", "C6_cu111_r120"]
    other_cases = ["C4_si001_r95", "C5_w110_r65"]

    for m, label, color, marker, ls in method_styles:
        pts_cu = [by_case_scan[(c, "polar", m)] for c in cu_cases if (c, "polar", m) in by_case_scan]
        pts_cu.sort(key=lambda r: int(r["n_order"]))
        if pts_cu:
            ns = [int(r["n_order"]) for r in pts_cu]
            ws = [float(r["wall_s"]) for r in pts_cu]
            ax_a.loglog(ns, ws, color=color, marker=marker, ls=ls, lw=1.8, ms=5.5, label=label)
        pts_oth = [by_case_scan[(c, "polar", m)] for c in other_cases if (c, "polar", m) in by_case_scan]
        if pts_oth:
            ns_o = [int(r["n_order"]) for r in pts_oth]
            ws_o = [float(r["wall_s"]) for r in pts_oth]
            ax_a.loglog(ns_o, ws_o, color=color, marker=marker, ls="none", ms=6.0, mfc="none", mew=1.4)

    # Annotate Cu case positions cleanly inside the plot bottom
    ax_a.set_ylim(1.5, 950.0)
    for cid, tag in [
        ("C1_cu111_r45", "C1 (3.4k)"),
        ("C2_cu111_r75", "C2 (10.4k)"),
        ("C3_cu111_r95", "C3 (22.7k)"),
        ("C6_cu111_r120", "C6 (43.1k)"),
    ]:
        n_val = int(by_case_scan[(cid, "polar", "gpu_k3_axial_tree")]["n_order"])
        ax_a.axvline(n_val, color="#cccccc", lw=0.7, ls=":", zorder=0)
        ax_a.text(
            n_val,
            0.03,
            tag,
            transform=ax_a.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=7.2,
            color="#444444",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75),
        )
    ax_a.text(43076, 480, "CPU LU skipped\n(~29.7 GiB > RAM)", ha="right", va="bottom", fontsize=7.5, color="#111111")
    ax_a.set_title("(a) Whole-Process Wall Time vs Matrix Order n (Polar)", fontsize=10.5, fontweight="bold")
    ax_a.set_xlabel("Matrix order n", fontsize=9)
    ax_a.set_ylabel("Wall time (s)", fontsize=9)
    ax_a.grid(True, which="both", alpha=0.25, lw=0.6)
    ax_a.legend(loc="upper left", fontsize=7.8, frameon=True, framealpha=0.92)

    # --- Panel (b): Speedups across C1..C6 ---
    case_order = ["C1_cu111_r45", "C5_w110_r65", "C4_si001_r95", "C2_cu111_r75", "C3_cu111_r95", "C6_cu111_r120"]
    short_lbl = ["C1\nCu 3.4k", "C5\nW 4.2k", "C4\nSi 10.3k", "C2\nCu 10.4k", "C3\nCu 22.7k", "C6\nCu 43.1k"]
    x = np.arange(len(case_order))
    w = 0.25

    sp_vs_lu = []
    sp_vs_cg_wall = []
    sp_vs_cg_solve = []
    for cid in case_order:
        gg = by_case_scan[(cid, "polar", "gpu_k3_axial_tree")]
        cg = by_case_scan[(cid, "polar", "cpu_gmres")]
        sp_vs_cg_wall.append(float(cg["wall_s"]) / float(gg["wall_s"]))
        sp_vs_cg_solve.append(float(cg["ms_solve_s"]) / float(gg["gpu_solve_s"]))
        if (cid, "polar", "cpu_lu") in by_case_scan:
            lu = by_case_scan[(cid, "polar", "cpu_lu")]
            sp_vs_lu.append(float(lu["wall_s"]) / float(gg["wall_s"]))
        else:
            sp_vs_lu.append(np.nan)

    b1 = ax_b.bar(x - w, sp_vs_lu, width=w, color="#444444", label="Wall speedup vs CPU Dense LU")
    b2 = ax_b.bar(x, sp_vs_cg_wall, width=w, color="#1f77b4", label="Wall speedup vs CPU Tree-GMRES")
    b3 = ax_b.bar(x + w, sp_vs_cg_solve, width=w, color="#d62728", label="Solve speedup (CPU ms_solve / GPU gpu_solve)")
    ax_b.set_yscale("log")
    ax_b.set_ylim(0.8, 220.0)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(short_lbl, fontsize=8)
    ax_b.set_ylabel("Speedup factor (×)", fontsize=9)
    ax_b.set_title("(b) GPU K3 Axial Tree-GMRES Speedup (Polar)", fontsize=10.5, fontweight="bold")
    ax_b.grid(True, which="both", axis="y", alpha=0.25, lw=0.6)
    ax_b.legend(loc="upper left", fontsize=7.8, frameon=True, framealpha=0.92)
    for bars in (b1, b2, b3):
        for rect in bars:
            h = rect.get_height()
            if np.isfinite(h):
                ax_b.text(
                    rect.get_x() + rect.get_width() / 2.0,
                    h * 1.07,
                    f"{h:.1f}×",
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    rotation=90 if h >= 10 else 0,
                )

    # --- Panel (c): Stacked timing breakdown for GPU K3 Axial Tree ---
    stack_runs = [
        ("C1_cu111_r45", "polar", "C1 polar"),
        ("C5_w110_r65", "polar", "C5 polar"),
        ("C4_si001_r95", "polar", "C4 polar"),
        ("C2_cu111_r75", "polar", "C2 polar"),
        ("C3_cu111_r95", "polar", "C3 polar"),
        ("C3_cu111_r95", "stereo", "C3 stereo"),
        ("C6_cu111_r120", "polar", "C6 polar"),
        ("C6_cu111_r120", "stereo", "C6 stereo"),
    ]
    y_pos = np.arange(len(stack_runs))
    comp_defs = [
        ("tree_setup_s", "CPU tree setup", "#ff7f0e"),
        ("gpu_setup_s", "GPU setup + H2D", "#9467bd"),
        ("gpu_matvec_s", "GPU matvec", "#d62728"),
        ("gpu_precond_s", "GPU tree precond", "#e377c2"),
        ("gpu_ortho_s", "GPU ortho + cycle", "#17becf"),
        ("remainder", "Python/ASE + T-mat/MS_CROSS", "#7f7f7f"),
    ]
    comp_vals: dict[str, list[float]] = {k: [] for k, _, _ in comp_defs}
    for cid, sc, _ in stack_runs:
        r = by_case_scan[(cid, sc, "gpu_k3_axial_tree")]
        wall = float(r["wall_s"])
        t_tree = float(r["tree_setup_s"])
        t_gset = float(r["gpu_setup_s"])
        t_gsol = float(r["gpu_solve_s"])
        t_mv = float(r["gpu_matvec_s"])
        t_pre = float(r["gpu_precond_s"])
        t_ort = float(r["gpu_ortho_s"])
        t_rem = max(0.0, wall - t_tree - t_gset - t_gsol)
        t_ort_adj = max(0.0, t_gsol - t_mv - t_pre)
        comp_vals["tree_setup_s"].append(t_tree)
        comp_vals["gpu_setup_s"].append(t_gset)
        comp_vals["gpu_matvec_s"].append(t_mv)
        comp_vals["gpu_precond_s"].append(t_pre)
        comp_vals["gpu_ortho_s"].append(t_ort_adj)
        comp_vals["remainder"].append(t_rem)

    left = np.zeros(len(stack_runs))
    for key, label, color in comp_defs:
        vals = np.array(comp_vals[key])
        ax_c.barh(y_pos, vals, left=left, height=0.62, color=color, label=label)
        left += vals
    for i, tot in enumerate(left):
        ax_c.text(tot + 0.4, i, f"{tot:.1f}s", va="center", ha="left", fontsize=7.5)
    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels([lbl for _, _, lbl in stack_runs], fontsize=8)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0, float(left.max()) * 1.16)
    ax_c.set_xlabel("Wall time (s)", fontsize=9)
    ax_c.set_title("(c) Wall-Time Breakdown: GPU K3 Axial Tree-GMRES", fontsize=10.5, fontweight="bold")
    ax_c.grid(True, axis="x", alpha=0.25, lw=0.6)
    ax_c.legend(loc="upper right", fontsize=7.5, frameon=True, framealpha=0.94)

    # --- Panel (d): Memory & VRAM vs matrix order n ---
    all_n = sorted({int(r["n_order"]) for r in polar})
    n_grid = np.geomspace(min(all_n) * 0.9, max(all_n) * 1.05, 100)
    mib_fp64_lu = 16.0 * (n_grid ** 2) / (1024.0 ** 2)
    mib_fp16_lu = 4.0 * (n_grid ** 2) / (1024.0 ** 2)
    ax_d.loglog(n_grid, mib_fp64_lu, color="#111111", ls=":", lw=1.2, label="16·n² (CPU FP64 Dense LU)")
    ax_d.loglog(n_grid, mib_fp16_lu, color="#8c564b", ls="--", lw=1.2, label="4·n² (GPU FP16 Dense)")

    for m, label, key, color, marker, ls in [
        ("cpu_lu", "CPU Dense LU RSS", "peak_rss_mib", "#111111", "o", "-"),
        ("cpu_gmres", "CPU Tree-GMRES RSS", "peak_rss_mib", "#1f77b4", "s", "-"),
        ("gpu_k3_axial_tree", "GPU K3 Tree RSS", "peak_rss_mib", "#d62728", "D", "-"),
        ("gpu_k3_axial_tree", "GPU K3 Tree VRAM total", "gpu_vram_info_mib", "#2ca02c", "^", "-"),
        ("gpu_k3_axial_tree", "GPU K3 Tree VRAM delta", "gpu_vram_delta_mib", "#17becf", "v", "--"),
    ]:
        pts = [by_case_scan[(c, "polar", m)] for c in cu_cases if (c, "polar", m) in by_case_scan]
        pts.sort(key=lambda r: int(r["n_order"]))
        ns = [int(r["n_order"]) for r in pts]
        ys = [float(r[key]) for r in pts]
        ax_d.loglog(ns, ys, color=color, marker=marker, ls=ls, lw=1.6, ms=5.0, label=label)
        # Also plot C4, C5 as hollow points
        pts_o = [by_case_scan[(c, "polar", m)] for c in other_cases if (c, "polar", m) in by_case_scan]
        if pts_o:
            ax_d.loglog(
                [int(r["n_order"]) for r in pts_o],
                [float(r[key]) for r in pts_o],
                color=color,
                marker=marker,
                ls="none",
                ms=5.5,
                mfc="none",
                mew=1.3,
            )

    ax_d.axhline(4096.0, color="#bcbd22", ls="-.", lw=1.4, label="4 GiB VRAM nominal (4096 MiB)")
    ax_d.axhline(3772.75, color="#e377c2", ls=":", lw=1.3, label="RTX A500 usable VRAM (3773 MiB)")
    ax_d.set_ylim(30.0, 1.8e5)
    ax_d.set_title("(d) Peak Host RSS & GPU VRAM vs Matrix Order n", fontsize=10.5, fontweight="bold")
    ax_d.set_xlabel("Matrix order n", fontsize=9)
    ax_d.set_ylabel("Memory (MiB)", fontsize=9)
    ax_d.grid(True, which="both", alpha=0.25, lw=0.6)
    ax_d.legend(loc="upper left", fontsize=6.9, ncol=2, frameon=True, framealpha=0.94)

    fig.suptitle(
        "Milestone 1 Performance & Memory Scaling (NVIDIA RTX A500 4 GiB vs 8-Thread CPU)",
        fontsize=13,
        fontweight="bold",
        y=0.965,
    )
    out = FIG_DIR / "pilot_performance.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_summary()
    bad = [r for r in rows if r["status"] != "ok"]
    if bad:
        raise RuntimeError(f"Non-ok rows present: {bad}")
    p1 = plot_polar_overlay(rows)
    p2 = plot_stereo_maps()
    p3 = plot_performance(rows)
    print(f"Wrote {p1}")
    print(f"Wrote {p2}")
    print(f"Wrote {p3}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
