"""
make_drawing.py -- dimensioned 2D engineering drawing (front view, y-z plane) of the
suspension hard points, generated from src/geometry.py (same numbers as the STEP files).
Outputs cad/drawings/front_view_dimensioned.{png,pdf}
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle   # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "cad"))
import geometry as g                     # noqa: E402
from build_cad import UPRIGHT_PROFILE_YZ  # noqa: E402

INK, DIM = "#191919", "#1757ac"


def dim_line(ax, p1, p2, text, off=0.0, fs=8):
    p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
    d = p2 - p1; n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
    a, b = p1 + off * n, p2 + off * n
    ax.annotate("", a, b, arrowprops=dict(arrowstyle="<->", color=DIM, lw=0.9))
    if off:
        for p, q in ((p1, a), (p2, b)):
            ax.plot(*np.array([p, q + 4 * np.sign(off) * n]).T, color=DIM, lw=0.5)
    m = (a + b) / 2
    ang = np.degrees(np.arctan2(d[1], d[0]))
    if ang > 90: ang -= 180
    if ang < -90: ang += 180
    ax.text(*(m + 9 * n * (1 if off >= 0 else -1)), text, rotation=ang, ha="center", va="center", fontsize=fs,
            color=DIM, bbox=dict(fc="white", ec="none", pad=0.6))


def main():
    fig, ax = plt.subplots(figsize=(16.5, 11.7))   # A3 landscape
    ax.set_aspect("equal"); ax.axis("off")
    yW, zW = g.W0
    R, hw = g.TYRE_RADIUS, g.TYRE_WIDTH / 2
    # tire & rim section (front view = rectangle with rounded shoulders)
    ax.add_patch(FancyBboxPatch((yW - hw + 45, 45), 2 * hw - 90, 2 * R - 90, boxstyle="round,pad=45",
                                fc="#f2f2f2", ec="#777777", lw=1))
    ax.add_patch(Rectangle((yW - g.RIM_WIDTH / 2, zW - g.RIM_FLANGE_RADIUS), g.RIM_WIDTH, 2 * g.RIM_FLANGE_RADIUS,
                           fc="#e4e4e4", ec="#888888", lw=0.8))
    ax.add_patch(Rectangle((yW - g.RIM_WIDTH / 2, zW - g.RIM_BARREL_INNER_R), g.RIM_WIDTH, 2 * g.RIM_BARREL_INNER_R,
                           fc="white", ec="#aaaaaa", lw=0.6, ls="--"))
    ax.add_patch(Polygon(UPRIGHT_PROFILE_YZ, closed=True, fc="#c9cdd2", ec=INK, lw=1.0))
    ax.add_patch(Rectangle((712, zW - 58), 60, 116, fc="#c9cdd2", ec=INK, lw=1.0))      # bearing boss
    # links
    for p, q, lab in ((g.A, g.C0, "LCA"), (g.B, g.D0, "UCA")):
        ax.plot(*np.array([p, q]).T, color="#2a5d9f", lw=6, solid_capstyle="round", alpha=0.85)
    ax.plot(*np.array([g.C0, g.D0]).T, color=INK, lw=1, ls="-.")           # kingpin axis
    kp_dir = (g.D0 - g.C0) / g.L3
    ax.plot(*np.array([g.C0 - kp_dir * 200, g.D0 + kp_dir * 120]).T, color=INK, lw=0.6, ls="-.")
    ax.plot(*np.array([g.COILOVER_E0, g.COILOVER_F]).T, color="#c98b06", lw=10, alpha=0.35, solid_capstyle="butt")
    ax.axhline(0, color=INK, lw=1.2); ax.text(130, -14, "GROUND (z = 0, static)", fontsize=8)
    ax.plot([yW, yW], [-40, 720], color=INK, lw=0.6, ls=(0, (12, 3, 2, 3)))  # wheel center-plane
    ax.plot([0, 0], [-40, 760], color=INK, lw=0.6, ls=(0, (12, 3, 2, 3)))
    ax.text(5, 770, "vehicle center-line (y = 0)", fontsize=8)
    # chassis hatch
    ax.add_patch(Rectangle((140, 150), 240, 85, fc="none", ec="#777777", hatch="///", lw=0.8))
    ax.add_patch(Rectangle((380, 150), 40, 610, fc="none", ec="#777777", hatch="///", lw=0.8))
    ax.text(150, 245, "chassis / subframe (fixed)", fontsize=8, color="#555555")
    # hard points
    for n in "ABCDW":
        p = g.P(n)
        ax.plot(*p, "o", ms=7, mfc="white", mec="#c0392b", mew=2, zorder=5)
        ax.text(p[0] - 14, p[1] + 12, n, fontsize=13, fontweight="bold", color="#c0392b", ha="right")
    ax.plot(*g.COILOVER_E0, "o", ms=5, color="#c98b06"); ax.text(*(g.COILOVER_E0 + [8, -18]), "E", fontsize=9)
    ax.plot(*g.COILOVER_F, "o", ms=5, color="#c98b06"); ax.text(*(g.COILOVER_F + [8, 4]), "F", fontsize=9)
    # dimensions: link lengths
    dim_line(ax, g.A, g.C0, f"L2 = {g.L2:.1f}", off=-38)
    dim_line(ax, g.B, g.D0, f"L4 = {g.L4:.1f}", off=36)
    dim_line(ax, g.C0, g.D0, f"L3 = {g.L3:.1f}", off=-70)
    dim_line(ax, g.C0, g.W0, f"p = {g.P_CW:.1f}", off=26, fs=7)
    # coordinate dimensions from datums (y from center-line, z from ground)
    ylev = -70
    for j, n in enumerate("ABDCW"):
        p = g.P(n)
        yy = ylev - 28 * j
        ax.annotate("", (0, yy), (p[0], yy), arrowprops=dict(arrowstyle="<->", color=DIM, lw=0.7))
        ax.plot([p[0], p[0]], [yy - 4, p[1] - 10], color=DIM, lw=0.35)
        ax.text(p[0] / 2, yy + 3, f"y_{n} = {p[0]:.0f}", fontsize=7.5, color=DIM, ha="center", va="bottom",
                bbox=dict(fc="white", ec="none", pad=0.3))
    for j, n in enumerate("CABWD"):
        p = g.P(n)
        xx = 1000 + 34 * j
        ax.annotate("", (xx, 0), (xx, p[1]), arrowprops=dict(arrowstyle="<->", color=DIM, lw=0.7))
        ax.plot([p[0] + 10, xx + 4], [p[1], p[1]], color=DIM, lw=0.35)
        ax.text(xx + 3, p[1] / 2, f"z_{n} = {p[1]:.0f}", fontsize=7.5, color=DIM, rotation=90, va="center",
                bbox=dict(fc="white", ec="none", pad=0.3))
    # angles
    s = g.design_summary()
    ax.text(520, 610, f"KPI = {s['kingpin_inclination_deg']:.2f}°", fontsize=9)
    ax.text(520, 590, f"scrub radius = {s['scrub_radius_mm']:.1f} mm (+)", fontsize=9)
    ax.text(230, 470, f"θ4,0 = {np.degrees(g.TH4_0):.2f}°", fontsize=8, color=DIM)
    ax.text(450, 200, f"θ2,0 = {np.degrees(g.TH2_0):.2f}°", fontsize=8, color=DIM)
    # tables
    rows = [("Pt", "y [mm]", "z [mm]", "description")] + [
        (n, f"{g.HARDPOINTS_YZ[n][0]:.1f}", f"{g.HARDPOINTS_YZ[n][1]:.1f}", d) for n, d in
        (("A", "LCA inboard pivot axis (// x)"), ("B", "UCA inboard pivot axis (// x)"),
         ("C", "lower ball joint"), ("D", "upper ball joint  [point of interest 2]"),
         ("W", "wheel center  [point of interest 1]"))] + [
        ("E", f"{g.COILOVER_E0[0]:.1f}", f"{g.COILOVER_E0[1]:.1f}", "coil-over lower eye (on LCA, visual)"),
        ("F", f"{g.COILOVER_F[0]:.1f}", f"{g.COILOVER_F[1]:.1f}", "coil-over upper mount (chassis, visual)")]
    tx, ty = 1170, 760
    ax.text(tx, ty + 25, "HARD POINTS  (frame {G}, x = 0 plane, static design position)", fontsize=10, fontweight="bold")
    for i, r in enumerate(rows):
        for j, (c, xo) in enumerate(zip(r, (0, 40, 120, 200))):
            ax.text(tx + xo, ty - 22 * i, c, fontsize=9, fontweight="bold" if i == 0 else None, family="monospace")
    specs = [
        f"L1 = |AB| (chassis)      = {g.L1:8.2f} mm", f"L2 = |AC| (LCA)          = {g.L2:8.2f} mm",
        f"L3 = |CD| (upright)      = {g.L3:8.2f} mm", f"L4 = |BD| (UCA)          = {g.L4:8.2f} mm",
        f"p  = |CW| (upright)      = {g.P_CW:8.2f} mm", f"UCA / LCA length ratio   = {g.L4 / g.L2:8.3f}",
        f"tire 225/45 R18: R = {g.TYRE_RADIUS:.0f} mm, width {g.TYRE_WIDTH:.0f} mm",
        f"rim 18 x 8, ET {g.WHEEL_OFFSET_ET:.0f}; hub face y = {g.HUB_FACE_Y:.0f}",
        f"track (2 y_W) = {2 * g.W0[0]:.0f} mm; static camber = {g.STATIC_CAMBER_DEG:.1f}°",
        f"static instant center IC = ({s['static_instant_centre_yz_mm'][0]:.0f}, {s['static_instant_centre_yz_mm'][1]:.0f})",
        f"LCA bushings x = ±{g.LCA_BUSHING_X[0]:.0f}, UCA bushings x = ±{g.UCA_BUSHING_X[0]:.0f}",
    ]
    ax.text(tx, ty - 22 * len(rows) - 25, "DERIVED DIMENSIONS", fontsize=10, fontweight="bold")
    for i, t in enumerate(specs):
        ax.text(tx, ty - 22 * len(rows) - 50 - 20 * i, t, fontsize=8.5, family="monospace")
    # frame glyph
    o = np.array([90, 640])
    ax.annotate("", o + [90, 0], o, arrowprops=dict(arrowstyle="-|>", color="#2ca02c", lw=1.5))
    ax.annotate("", o + [0, 90], o, arrowprops=dict(arrowstyle="-|>", color="#1f5fd6", lw=1.5))
    ax.plot(*o, "o", mfc="white", mec="#d62728", ms=9); ax.plot(*o, ".", color="#d62728", ms=4)
    ax.text(o[0] + 95, o[1] - 5, "y (left = outboard)", fontsize=8); ax.text(o[0] - 10, o[1] + 98, "z (up)", fontsize=8)
    ax.text(o[0] - 18, o[1] - 52, "x (forward, out of page)\nframe {G} axes (ISO 8855)", fontsize=8)
    # title block
    ax.add_patch(Rectangle((1165, -250), 600, 120, fc="white", ec=INK, lw=1.2))
    ax.text(1175, -155, "DOUBLE-WISHBONE SUSPENSION, LEFT-FRONT CORNER", fontsize=10, fontweight="bold")
    ax.text(1175, -178, "Front view (looking rearward), hard points & link geometry", fontsize=8.5)
    ax.text(1175, -200, "Units: mm   Scale: n.t.s.   Source: src/geometry.py (= STEP files)", fontsize=8.5)
    ax.text(1175, -222, "Generated by cad/make_drawing.py   Sheet 1/1", fontsize=8.5)
    ax.set_xlim(-20, 1790); ax.set_ylim(-260, 820)
    out = ROOT / "cad" / "drawings"; out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "front_view_dimensioned.png", dpi=130, bbox_inches="tight", facecolor="white")
    fig.savefig(out / "front_view_dimensioned.pdf", bbox_inches="tight", facecolor="white")
    print("wrote", out / "front_view_dimensioned.png")


if __name__ == "__main__":
    main()
