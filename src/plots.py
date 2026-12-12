"""
plots.py -- all result figures (results/plots/*.png).  Data come from simulate.run().
Colors: reference categorical palette, fixed order
    slot 1 blue   -> wheel center W   (point of interest 1)
    slot 2 orange -> upper ball joint D (point of interest 2)
    slot 3 aqua   -> third series (lower ball joint C / UCA)
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geometry as g              # noqa: E402
import kinematics as k            # noqa: E402
import simulate                   # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "plots"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 10, "axes.titlesize": 11,
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.8, "legend.frameon": False, "text.color": INK,
    "axes.titlelocation": "left", "axes.titleweight": "bold",
})


def phase_bands(ax, t):
    """Shade compression (s>0) half-cycle lightly so phases read at a glance."""
    ax.axvspan(0, 0.5 / g.F_HZ, color="#f3f3f3", zorder=0, lw=0)
    ax.axhline(0, color="#aaaaaa", lw=0.8, zorder=1)
    tr = ax.get_xaxis_transform()
    ax.text(0.25 / g.F_HZ, 1.0, "compression (s > 0)", transform=tr, ha="center", va="bottom", fontsize=7.5, color=INK2)
    ax.text(0.75 / g.F_HZ, 1.0, "rebound (s < 0)", transform=tr, ha="center", va="bottom", fontsize=7.5, color=INK2)


def end_label(ax, x, y, text, color):
    ax.annotate(text, (x[-1], y[-1]), xytext=(4, 0), textcoords="offset points",
                va="center", fontsize=9, color=INK)
    ax.plot(x[-1], y[-1], "o", color=color, ms=4)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def fig_input(sol):
    fig, axs = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
    for ax, y, lab in zip(axs, [sol.s, sol.sd / 1000, sol.sdd / 1000],
                          ["s  [mm]", "ds/dt  [m/s]", "d²s/dt²  [m/s²]"]):
        phase_bands(ax, sol.t); ax.plot(sol.t, y, color=BLUE); ax.set_ylabel(lab)
    fig.suptitle("Prescribed input: wheel-center vertical travel  s(t) = 75 sin(2π·1 Hz·t) mm", x=0.01, ha="left", fontweight="bold")
    axs[-1].set_xlabel("time t  [s]")
    save(fig, "fig01_input_motion.png")


def two_point_fig(sol, qty, title, unit, scale, fname, rel=False):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    src = {"pos": sol.pos, "vel": sol.vel, "acc": sol.acc}[qty]
    ref = {"W": g.W0, "D": g.D0}
    for j, (ax, comp) in enumerate(zip(axs, ["y (lateral, + outboard)", "z (vertical, + up)"])):
        phase_bands(ax, sol.t)
        for p, col in (("W", BLUE), ("D", ORANGE)):
            y = (src[p][:, j] - (ref[p][j] if rel else 0)) * scale
            ax.plot(sol.t, y, color=col, label={"W": "W  wheel center", "D": "D  upper ball joint"}[p])
            end_label(ax, sol.t, y, p, col)
        ax.set_title(f"{comp}", pad=14); ax.set_xlabel("time t  [s]"); ax.set_ylabel(unit)
    axs[0].legend(loc="lower left", fontsize=8.5)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout()
    save(fig, fname)


def fig_upright_angular(sol):
    fig, axs = plt.subplots(3, 1, figsize=(8, 7.5), sharex=True)
    data = [(np.degrees(sol.phi_upright), "φ = θ₃ − θ₃₀  [deg]"),
            (sol.qd[:, 1], "ω₃  [rad/s]"), (sol.qdd[:, 1], "α₃  [rad/s²]")]
    for ax, (y, lab) in zip(axs, data):
        phase_bands(ax, sol.t); ax.plot(sol.t, y, color=BLUE); ax.set_ylabel(lab)
    fig.suptitle("Upright (rigid body 3): angular displacement, velocity, acceleration about +x", x=0.01, ha="left", fontweight="bold")
    axs[-1].set_xlabel("time t  [s]")
    save(fig, "fig05_upright_angular_motion.png")


def fig_links_angular(sol):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    series = [("LCA (θ₂)", 0, BLUE), ("upright (θ₃)", 1, ORANGE), ("UCA (θ₄)", 2, AQUA)]
    for ax, arr, lab in ((axs[0], sol.qd, "ω  [rad/s]"), (axs[1], sol.qdd, "α  [rad/s²]")):
        phase_bands(ax, sol.t)
        for name, i, c in series:
            ax.plot(sol.t, arr[:, i], color=c, label=name)
        ax.set_ylabel(lab); ax.set_xlabel("time t  [s]")
    axs[0].set_title("Angular velocities of all moving links", pad=14); axs[1].set_title("Angular accelerations", pad=14)
    axs[0].legend(fontsize=8.5, loc="lower left")
    fig.tight_layout()
    save(fig, "fig06_link_angular_motion.png")


def fig_camber(sol, scols, sweep):
    sw = dict(zip(scols, sweep.T))
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.3))
    ax = axs[0]; phase_bands(ax, sol.t)
    ax.plot(sol.t, sol.camber_deg, color=BLUE)
    ax.set_title("Camber vs time", pad=14); ax.set_xlabel("time t  [s]"); ax.set_ylabel("camber γ  [deg]  (− = top inboard)")
    ax = axs[1]
    ax.plot(sw["s_mm"], sw["camber_deg"], color=BLUE)
    ax.axhline(0, color="#aaaaaa", lw=0.8); ax.axvline(0, color="#aaaaaa", lw=0.8)
    for sv in (-75, -50, -25, 25, 50, 75):
        i = int(np.argmin(np.abs(sw["s_mm"] - sv)))
        ax.plot(sw["s_mm"][i], sw["camber_deg"][i], "o", color=BLUE, ms=4)
        ax.annotate(f"{sw['camber_deg'][i]:+.2f}°", (sw["s_mm"][i], sw["camber_deg"][i]),
                    xytext=(5, 6) if sv < 0 else (-6, -14), ha="left" if sv < 0 else "right",
                    textcoords="offset points", fontsize=8.5)
    ax.set_title("Camber vs wheel travel (kinematic curve)")
    ax.set_xlabel("wheel travel s  [mm]   (rebound ←  → bump)"); ax.set_ylabel("camber γ  [deg]")
    ax = axs[2]
    ax.plot(sw["s_mm"], sw["W_lateral_change_mm"], color=BLUE, label="W  wheel center Δy")
    ax.plot(sw["s_mm"], sw["D_y_mm"] - g.D0[0], color=ORANGE, label="D  upper ball joint Δy")
    end_label(ax, sw["s_mm"], sw["W_lateral_change_mm"], "W", BLUE)
    end_label(ax, sw["s_mm"], sw["D_y_mm"] - g.D0[0], "D", ORANGE)
    ax.axhline(0, color="#aaaaaa", lw=0.8); ax.axvline(0, color="#aaaaaa", lw=0.8)
    ax.set_title("Lateral displacement vs travel"); ax.set_xlabel("wheel travel s  [mm]")
    ax.set_ylabel("Δy  [mm]  (+ outboard)"); ax.legend(fontsize=8.5, loc="lower center")
    fig.tight_layout()
    save(fig, "fig07_camber_and_lateral_vs_travel.png")


def draw_linkage(ax, q, style, label=None):
    th2, th3, th4 = q
    C = g.A + g.L2 * np.array([np.cos(th2), np.sin(th2)])
    D = C + g.L3 * np.array([np.cos(th3), np.sin(th3)])
    W = C + g.P_CW * np.array([np.cos(th3 + g.BETA), np.sin(th3 + g.BETA)])
    ax.plot(*np.array([g.A, C]).T, **style); ax.plot(*np.array([g.B, D]).T, **style)
    ax.fill(*np.array([C, W, D]).T, alpha=0.08, color=style["color"], lw=0)
    ax.plot(*np.array([C, D, W, C]).T, **style, label=label)
    # wheel plane (vertical line through W rotated by camber) and tire outline
    phi = th3 - g.TH3_0
    zU = np.array([-np.sin(phi), np.cos(phi)])
    ax.plot(*np.array([W - 120 * zU, W + 120 * zU]).T, ls=":", lw=1.2, color=style["color"])
    return C, D, W


def fig_trajectories(sol, scols, sweep):
    sw = dict(zip(scols, sweep.T))
    fig, ax = plt.subplots(figsize=(9, 7.5))
    ax.grid(False)
    poses = [(-g.S_AMP, "#b5b5b5", f"full rebound s = −{g.S_AMP:.0f} mm"), (0.0, "#707070", "design s = 0"),
             (g.S_AMP, "#191919", f"full bump s = +{g.S_AMP:.0f} mm")]
    for sv, col, lab in poses:
        q, _, _ = k.solve_position(sv, [g.TH2_0, g.TH3_0, g.TH4_0])
        draw_linkage(ax, q, {"color": col, "lw": 2.0, "marker": "o", "ms": 4}, lab)
    ax.plot(sw["D_y_mm"], sw["D_z_mm"], color=ORANGE, lw=3, alpha=0.8, label="path of D")
    ax.plot(sw["W_y_mm"], sw["W_z_mm"], color=BLUE, lw=3, alpha=0.8, label="path of W")
    for n in "AB":
        ax.plot(*g.P(n), "s", color="#444444", ms=8)
        ax.annotate(n, g.P(n), xytext=(-14, 4), textcoords="offset points", fontsize=11, fontweight="bold")
    for n, off in (("C", (8, -12)), ("D", (-16, 8)), ("W", (10, 0))):
        ax.annotate(n, g.P(n), xytext=off, textcoords="offset points", fontsize=11, fontweight="bold")
    ax.plot([g.A[0] - 60, g.B[0] - 60], [0, 0], alpha=0)  # keep chassis in view
    ax.axhline(0, color="#999999", lw=1); ax.text(330, 6, "ground at static ride height (z = 0)", fontsize=8, color=INK2)
    ax.set_aspect("equal"); ax.set_xlim(300, 960); ax.set_ylim(-20, 700)
    ax.set_xlabel("y  [mm]  (lateral, + outboard)"); ax.set_ylabel("z  [mm]  (vertical, + up)")
    ax.set_title("Front view {G}: linkage at rebound / design / bump and paths of the points of interest")
    ax.text(800, 220, "dotted: wheel plane\n(camber)", fontsize=8, color=INK2, va="center")
    ax.legend(loc="upper left", fontsize=8.5)
    save(fig, "fig08_front_view_linkage_and_paths.png")


def main():
    sol = simulate.run()
    scols, sweep = simulate.sweep_vs_travel()
    fig_input(sol)
    two_point_fig(sol, "pos", "Displacement of the points of interest from the design position", "Δ position  [mm]",
                  1.0, "fig02_position.png", rel=True)
    two_point_fig(sol, "vel", "Velocity of the points of interest (rigid-body relation  v = v_C + ω₃ × r)",
                  "velocity  [m/s]", 1e-3, "fig03_velocity.png")
    two_point_fig(sol, "acc", "Acceleration of the points of interest (a = a_C + α₃ × r − ω₃² r)",
                  "acceleration  [m/s²]", 1e-3, "fig04_acceleration.png")
    fig_upright_angular(sol)
    fig_links_angular(sol)
    fig_camber(sol, scols, sweep)
    fig_trajectories(sol, scols, sweep)


if __name__ == "__main__":
    main()
