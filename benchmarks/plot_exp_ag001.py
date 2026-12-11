#!/usr/bin/env python3
"""Generate publication-quality experimental Ag(001) 1,118.70 eV XPD validation figure
comparing Experiment, Max Dense LU CPU, Max Series Expansion (MsSpec_SE_fast), and GPU GMRES."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from scipy.interpolate import RegularGridInterpolator

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "exp_ag001"

C_DARK = "#1F2933"
C_BLUE = "#0072B2"
C_VERMILION = "#D55E00"
C_GREEN = "#009E73"


def build_exp_c4_grid(th_e: np.ndarray, ph_e: np.ndarray, chi_e: np.ndarray, phi0: float):
    """Build 4-fold crystal-symmetrized polar-azimuthal map from the measured 97-deg sector."""
    th_u = np.sort(np.unique(th_e))
    ph_c = (ph_e - phi0) % 360.0
    ph_grid = np.linspace(0.0, 360.0, 361)
    ang_all, val_all, th_all = [], [], []
    for shift in (0.0, 90.0, 180.0, 270.0):
        th_all.append(th_e)
        ang_all.append((ph_c + shift) % 360.0)
        val_all.append(chi_e)
    th_all = np.concatenate(th_all)
    ang_all = np.concatenate(ang_all)
    val_all = np.concatenate(val_all)

    chi_2d = np.zeros((len(th_u), len(ph_grid)), dtype=float)
    for i, tv in enumerate(th_u):
        m = np.abs(th_all - tv) < 0.1
        pr = ang_all[m]
        vr = val_all[m]
        bins = np.round(pr).astype(int) % 360
        sums = np.bincount(bins, weights=vr, minlength=360)
        cnts = np.bincount(bins, minlength=360)
        valid = cnts > 0
        vals = np.interp(np.arange(360), np.where(valid)[0], sums[valid] / cnts[valid], period=360)
        chi_2d[i, :360] = vals
        chi_2d[i, 360] = vals[0]
    return th_u, ph_grid, chi_2d


def stereo_cart_image(th_deg: np.ndarray, ph_deg: np.ndarray, chi_2d: np.ndarray, th_max: float = 70.0, n_pix: int = 340):
    """Project (theta, phi) anisotropy map onto normalized stereographic disk (r = tan(theta/2))."""
    chi_p = chi_2d.copy()
    chi_p[:, -1] = chi_p[:, 0]
    interp = RegularGridInterpolator((th_deg, ph_deg), chi_p, method="linear", bounds_error=False, fill_value=np.nan)

    r_max = np.tan(np.deg2rad(th_max) / 2.0)
    gx = np.linspace(-r_max, r_max, n_pix)
    gy = np.linspace(-r_max, r_max, n_pix)
    xx, yy = np.meshgrid(gx, gy)
    rr = np.hypot(xx, yy)
    th_m = 2.0 * np.rad2deg(np.arctan(rr))
    ph_m = np.rad2deg(np.arctan2(yy, xx)) % 360.0
    img = interp(np.column_stack([th_m.ravel(), ph_m.ravel()])).reshape(n_pix, n_pix)
    img[rr > r_max] = np.nan
    return gx / r_max, gy / r_max, img


def draw_stereo_guides(ax, th_max: float = 70.0, show_sector: bool = False, phi0: float = 37.75):
    """Draw circular horizon, polar angle rings, and crystallographic axis markers."""
    r_max = np.tan(np.deg2rad(th_max) / 2.0)
    ang = np.linspace(0.0, 2.0 * np.pi, 361)
    ax.plot(np.cos(ang), np.sin(ang), color=C_DARK, lw=1.0)
    for t_ring, lbl in [(30.0, r"30$^\circ$"), (54.7, r"55$^\circ$")]:
        r_n = np.tan(np.deg2rad(t_ring) / 2.0) / r_max
        ax.plot(r_n * np.cos(ang), r_n * np.sin(ang), "--", color="white", lw=0.6, alpha=0.65)
        ax.text(0.04, r_n + 0.02, lbl, color="white", fontsize=5.5, ha="left", va="bottom", alpha=0.85)
    r101 = np.tan(np.deg2rad(45.0) / 2.0) / r_max
    r111 = np.tan(np.deg2rad(54.7) / 2.0) / r_max
    ax.plot([r101], [0.0], "o", mfc="none", mec="#56B4E9", ms=4.5, mew=0.95)
    ax.text(r101 + 0.04, -0.10, r"$\langle 101 \rangle$", color="#56B4E9", fontsize=5.7, fontweight="bold")
    ax.plot([r111 * np.cos(np.pi / 4)], [r111 * np.sin(np.pi / 4)], "^", mfc="none", mec="#F0E442", ms=4.5, mew=0.95)
    ax.text(r111 * 0.707 + 0.03, r111 * 0.707 + 0.04, r"$\langle 111 \rangle$", color="#F0E442", fontsize=5.7, fontweight="bold")
    if show_sector:
        for edge_deg in (30.0 - phi0, 127.0 - phi0):
            er = np.deg2rad(edge_deg)
            ax.plot([0.0, np.cos(er)], [0.0, np.sin(er)], ":", color="white", lw=0.9, alpha=0.9)
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.set_aspect("equal")
    ax.axis("off")


def main() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 8.0,
        "axes.linewidth": 0.75,
    })
    maps = np.load(OUT_DIR / "exp_vs_sim_maps.npz")
    maps_extra = np.load(OUT_DIR / "exp_vs_sim_maps_extra.npz")
    summary = json.loads((OUT_DIR / "summary.json").read_text())
    extra = json.loads((OUT_DIR / "extra_baselines.json").read_text())

    radii_rows = summary["radii"]
    base = summary["baseline_r5p5_p1"]
    max_lu = extra["max_dense_lu"]
    max_se = extra["max_se_triple_dw"]

    th_e = maps["th_exp"]
    ph_e = maps["ph_exp"]
    chi_e = maps["chi_exp"]
    th_g = maps["th_grid"]
    ph_g = maps["ph_grid"]
    chi2d_lu = maps_extra["chi2d_max_lu"]
    chi2d_se = maps_extra["chi2d_se_trip_dw"]
    chi2d_large = maps["chi2d_R10p5"]
    phi0 = float(maps["phi0_R10p5"])

    th_eu, ph_eu, chi2d_exp = build_exp_c4_grid(th_e, ph_e, chi_e, phi0)

    m_fit = (th_eu <= 70.0)
    _, _, img_exp = stereo_cart_image(th_eu[m_fit], ph_eu, chi2d_exp[m_fit], th_max=70.0)
    m_g70 = (th_g <= 70.0)
    _, _, img_lu = stereo_cart_image(th_g[m_g70], ph_g, chi2d_lu[m_g70], th_max=70.0)
    _, _, img_se = stereo_cart_image(th_g[m_g70], ph_g, chi2d_se[m_g70], th_max=70.0)
    _, _, img_gpu = stereo_cart_image(th_g[m_g70], ph_g, chi2d_large[m_g70], th_max=70.0)

    vmin, vmax = -0.25, 0.50
    fig = plt.figure(figsize=(9.6, 5.8), dpi=300)
    outer = gridspec.GridSpec(2, 1, height_ratios=[0.92, 1.20], hspace=0.35)

    # Top row: 4 stereographic maps (a) Experiment, (b) Max Dense LU CPU, (c) Max Series Expansion, (d) GPU GMRES
    top = gridspec.GridSpecFromSubplotSpec(
        1, 5, subplot_spec=outer[0], width_ratios=[1.0, 1.0, 1.0, 1.0, 0.052], wspace=0.17
    )

    ax_a = fig.add_subplot(top[0, 0])
    im = ax_a.imshow(img_exp, extent=[-1, 1, -1, 1], origin="lower", cmap="inferno", vmin=vmin, vmax=vmax)
    draw_stereo_guides(ax_a, show_sector=True, phi0=phi0)
    ax_a.set_title(
        r"(a) Experiment: Ag(001) $3d_{5/2}$" + "\n"
        + r"1,118.7 eV, 2,050 angles" + "\n"
        + r"($C_4$-folded measured sector)",
        fontsize=6.2, fontweight="bold", pad=4, linespacing=1.16,
    )

    ax_b = fig.add_subplot(top[0, 1])
    ax_b.imshow(img_lu, extent=[-1, 1, -1, 1], origin="lower", cmap="inferno", vmin=vmin, vmax=vmax)
    draw_stereo_guides(ax_b, show_sector=False)
    lu_min = max_lu["lu_wall_6layers_est_s"] / 60.0
    ax_b.set_title(
        r"(b) Max Dense LU CPU ($R = 5.5\,\mathrm{\AA}$)" + "\n"
        + rf"26–43 atoms, 16.4 GiB ({lu_min:.0f} min)" + "\n"
        + rf"$R_a = {max_lu['R_a']:.3f}$, $r = {max_lu['pearson_r']:.3f}$",
        fontsize=6.2, fontweight="bold", pad=4, linespacing=1.16,
    )

    ax_c = fig.add_subplot(top[0, 2])
    ax_c.imshow(img_se, extent=[-1, 1, -1, 1], origin="lower", cmap="inferno", vmin=vmin, vmax=vmax)
    draw_stereo_guides(ax_c, show_sector=False)
    ax_c.set_title(
        rf"(c) Max Series Exp. ($R = {max_se['radius']:.1f}\,\mathrm{{\AA}}$, $n = {max_se['scattering_order']}$)" + "\n"
        + rf"{max_se['na_min']}–{max_se['na_max']} atoms, {max_se['rss_max_gib']:.1f} GiB ({max_se['wall_6layers_s']:.0f} s)" + "\n"
        + rf"$R_a = {max_se['R_a']:.3f}$, $r = {max_se['pearson_r']:.3f}$",
        fontsize=6.2, fontweight="bold", pad=4, linespacing=1.16,
    )

    ax_d_map = fig.add_subplot(top[0, 3])
    ax_d_map.imshow(img_gpu, extent=[-1, 1, -1, 1], origin="lower", cmap="inferno", vmin=vmin, vmax=vmax)
    draw_stereo_guides(ax_d_map, show_sector=False)
    r_last = radii_rows[-1]
    na_max = max(
        json.loads((OUT_DIR / "runs" / f"R{r_last['radius_a']:.1f}_p{p}_gpu_best" / "row.json").read_text())["na"]
        for p in range(6)
    )
    ax_d_map.set_title(
        rf"(d) Exact GPU GMRES ($R = 10.5\,\mathrm{{\AA}}$)" + "\n"
        + rf"0.93 GiB VRAM vs. {r_last['dense_max_gib']:.0f} GiB LU" + "\n"
        + rf"$R_a = {r_last['R_a']:.3f}$, $r = {r_last['pearson_r']:.3f}$",
        fontsize=6.2, fontweight="bold", pad=4, linespacing=1.16,
    )

    cax = fig.add_subplot(top[0, 4])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(r"Anisotropy $\chi(\theta,\phi)$", fontsize=7.2)
    cb.ax.tick_params(labelsize=6.5)

    # Bottom row: (e) Azimuthal cuts & (f) Convergence vs dense memory
    bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1.12, 1.0], wspace=0.28)
    cuts_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=bot[0, 0], hspace=0.18)

    ring_specs = [
        (44.0, r"$\theta = 44^\circ$ ($\langle 101 \rangle$ ring)"),
        (54.0, r"$\theta = 54^\circ$ ($\langle 111 \rangle$ ring)"),
    ]
    for idx, (target_th, title_lbl) in enumerate(ring_specs):
        ax = fig.add_subplot(cuts_gs[idx, 0])
        m_t = np.abs(th_e - target_th) < 0.1
        ph_c = ph_e[m_t] - phi0
        ord_e = np.argsort(ph_c)
        ph_c = ph_c[ord_e]
        ye = chi_e[m_t][ord_e]

        ig = int(np.argmin(np.abs(th_g - target_th)))
        ph_cut = np.linspace(-10.0, 92.0, 205)
        p_mod = ph_cut % 360.0
        y_lu = np.interp(p_mod, ph_g, chi2d_lu[ig])
        y_se = np.interp(p_mod, ph_g, chi2d_se[ig])
        y_gpu = np.interp(p_mod, ph_g, chi2d_large[ig])

        y_top = max(float(np.max(y_se)), float(np.max(y_gpu)), float(np.max(ye))) * 1.15
        y_bot = min(-0.28, float(np.min([y_se.min(), y_gpu.min(), ye.min()])) * 1.12)

        ax.plot(ph_c, ye, "o", color=C_DARK, ms=2.2, alpha=0.85, label="Expt. (CEA Saclay)")
        ax.plot(ph_cut, y_lu, "--", color=C_VERMILION, lw=1.15, label=r"Max Dense LU ($R=5.5\,\mathrm{\AA}$)")
        ax.plot(ph_cut, y_se, "-.", color=C_GREEN, lw=1.15, label=r"Max Series Exp. ($R=9.5\,\mathrm{\AA}, n=6$)")
        ax.plot(ph_cut, y_gpu, "-", color=C_BLUE, lw=1.35, label=r"GPU GMRES ($R=10.5\,\mathrm{\AA}$)")
        ax.axhline(0.0, color="#9AA5B1", lw=0.6, ls=":")
        if idx == 0:
            y_top = max(y_top, 1.05)
            ax.set_title(r"(e) Azimuthal anisotropy cuts ($\phi_0 = 37.8^\circ$)", loc="left", fontsize=7.2, fontweight="bold", pad=6)
            ax.text(0.50, 0.94, title_lbl, transform=ax.transAxes, va="top", ha="center", fontsize=6.2, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#D0D7DE", alpha=0.92))
            ax.legend(loc="upper center", bbox_to_anchor=(0.50, 0.77), ncol=2, fontsize=5.25,
                      frameon=True, facecolor="white", edgecolor="#D0D7DE", borderpad=0.18, columnspacing=0.8)
            ax.set_xticklabels([])
        else:
            y_top = max(y_top, 0.88)
            ax.text(0.03, 0.92, title_lbl, transform=ax.transAxes, va="top", ha="left", fontsize=6.2, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#D0D7DE", alpha=0.92))
            ax.set_xlabel(r"Crystal azimuth $\phi - \phi_0$ (deg)", fontsize=7.4)

        ax.set_xlim(-10.0, 92.0)
        ax.set_xticks([0, 45, 90])
        ax.set_ylim(y_bot, y_top)
        ax.tick_params(direction="in", top=True, right=True, labelsize=6.5)
        ax.set_ylabel(r"$\chi(\theta,\phi)$", fontsize=7.2)

    # Panel (f): Convergence R_a and Pearson r vs dense 16N^2 matrix memory
    ax_f = fig.add_subplot(bot[0, 1])
    dense_gibs = np.array([r["dense_max_gib"] for r in radii_rows])
    ra_vals = np.array([r["R_a"] for r in radii_rows])
    rc_vals = np.array([r["pearson_r"] for r in radii_rows])
    rads = [r["radius_a"] for r in radii_rows]

    ax_f.axvline(30.0, color="#6E7781", ls=":", lw=1.1)
    ax_f.axvspan(30.0, 1400.0, color="#FDECEC", alpha=0.55)
    ax_f.text(34.0, 0.578, "30 GiB workstation\ndense LU ceiling", color="#8B0000", fontsize=5.8, fontweight="bold", va="top")

    l1 = ax_f.plot(dense_gibs, ra_vals, "-o", color=C_BLUE, lw=1.4, ms=4.5, label=r"$R_a$ GPU GMRES (left)")
    r95_dense = float([r for r in radii_rows if abs(r["radius_a"] - 9.5) < 0.05][0]["dense_max_gib"])
    l_se = ax_f.plot([r95_dense], [max_se["R_a"]], "*", color=C_GREEN, ms=8.5, markeredgecolor=C_DARK,
                     markeredgewidth=0.55, zorder=6, label=rf"$R_a$ Series Exp. ($R=9.5\,\mathrm{{\AA}}$)")

    ax_f.set_xscale("log")
    ax_f.set_xlim(11.0, 1300.0)
    ax_f.set_ylim(0.34, 0.59)
    ax_f.set_xlabel(r"Peak dense $16N^2$ matrix footprint (GiB)", fontsize=7.4)
    ax_f.set_ylabel(r"Experimental reliability $R_a$", color=C_BLUE, fontsize=7.4)
    ax_f.tick_params(axis="y", colors=C_BLUE, direction="in", labelsize=6.5)
    ax_f.tick_params(axis="x", direction="in", top=True, labelsize=6.5)
    ax_f.grid(True, which="major", ls=":", lw=0.45, alpha=0.6)

    ax_f2 = ax_f.twinx()
    l2 = ax_f2.plot(dense_gibs, rc_vals, "--s", color=C_VERMILION, lw=1.35, ms=4.0, label=r"$r$ GPU GMRES (right)")
    l_se2 = ax_f2.plot([r95_dense], [max_se["pearson_r"]], "D", color=C_GREEN, ms=4.5, markeredgecolor=C_DARK,
                       markeredgewidth=0.55, zorder=6, label=rf"$r$ Series Exp. ($R=9.5\,\mathrm{{\AA}}$)")
    ax_f2.set_ylim(0.42, 0.72)
    ax_f2.set_ylabel(r"Pattern correlation $r$", color=C_VERMILION, fontsize=7.4)
    ax_f2.tick_params(axis="y", colors=C_VERMILION, direction="in", labelsize=6.5)

    offsets = [(4, 7), (-6, -11), (5, 7), (14, 7), (-18, 6)]
    for dg, ra, rad, (ox, oy) in zip(dense_gibs, ra_vals, rads, offsets):
        lbl = rf"{rad:.1f}$\,\mathrm{{\AA}}$" + (" (Max LU)" if abs(rad - 5.5) < 0.05 else "")
        ax_f.annotate(lbl, xy=(dg, ra), xytext=(ox, oy),
                      textcoords="offset points", ha="center", fontsize=5.6, color=C_DARK,
                      bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.78))

    lines = l1 + l_se + l2 + l_se2
    labels = [ln.get_label() for ln in lines]
    ax_f.legend(lines, labels, loc="lower left", fontsize=5.15,
                frameon=True, facecolor="white", edgecolor="#D0D7DE", borderpad=0.22)
    ax_f.set_title(
        "(f) Convergence beyond 30 GiB RAM\n"
        + rf"$R=5.5\,\mathrm{{\AA}}$: {base['speedup_vs_lu']:.0f}$\times$ vs. 20T LU ({base['cpu_lu_20t_solve_s']:.0f} s vs. {base['gpu_solve_lu_plane_s']:.2f} s)",
        fontsize=6.9, fontweight="bold", pad=4, linespacing=1.18,
    )

    fig.subplots_adjust(left=0.055, right=0.935, top=0.89, bottom=0.09)
    fig.savefig(OUT_DIR / "fig_exp_ag001_validation.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_exp_ag001_validation.png", dpi=240, bbox_inches="tight")
    print("Saved fig_exp_ag001_validation.pdf and .png")


if __name__ == "__main__":
    main()
