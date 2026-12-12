"""
simulate.py -- run the kinematic analysis and write the raw results.

Outputs (results/data/):
  kinematics_timeseries.csv   every quantity at every time step (SI-friendly units in header)
  kinematic_curves_vs_travel.csv  quasi-static sweep s = -75 ... +75 mm (geometry-only curves)
  summary.json                extrema, ranges, static design numbers
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geometry as g          # noqa: E402
import kinematics as k        # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "data"


def run() -> k.Solution:
    return k.solve(k.default_time())


def timeseries_table(sol: k.Solution) -> tuple[list[str], np.ndarray]:
    W, D, C = sol.pos["W"], sol.pos["D"], sol.pos["C"]
    vW, vD, vC = sol.vel["W"], sol.vel["D"], sol.vel["C"]
    aW, aD, aC = sol.acc["W"], sol.acc["D"], sol.acc["C"]
    ic = np.array([k.instant_centre(C[i], D[i]) for i in range(len(sol.t))])
    # lowest point of the rigid CAD tire (where the shaker pad touches it)
    phi = sol.phi_upright
    contact_y, contact_z = k.tyre_lowest_point(W, phi).T
    cols = {
        "t_s": sol.t,
        "s_mm": sol.s, "sdot_mm_s": sol.sd, "sddot_mm_s2": sol.sdd,
        "theta2_LCA_deg": np.degrees(sol.q[:, 0]), "theta3_upright_deg": np.degrees(sol.q[:, 1]),
        "theta4_UCA_deg": np.degrees(sol.q[:, 2]),
        "omega2_LCA_rad_s": sol.qd[:, 0], "omega3_upright_rad_s": sol.qd[:, 1], "omega4_UCA_rad_s": sol.qd[:, 2],
        "alpha2_LCA_rad_s2": sol.qdd[:, 0], "alpha3_upright_rad_s2": sol.qdd[:, 1], "alpha4_UCA_rad_s2": sol.qdd[:, 2],
        "phi_upright_rotation_deg": np.degrees(phi), "camber_deg": sol.camber_deg,
        "W_y_mm": W[:, 0], "W_z_mm": W[:, 1], "W_vy_mm_s": vW[:, 0], "W_vz_mm_s": vW[:, 1],
        "W_ay_mm_s2": aW[:, 0], "W_az_mm_s2": aW[:, 1],
        "D_y_mm": D[:, 0], "D_z_mm": D[:, 1], "D_vy_mm_s": vD[:, 0], "D_vz_mm_s": vD[:, 1],
        "D_ay_mm_s2": aD[:, 0], "D_az_mm_s2": aD[:, 1],
        "C_y_mm": C[:, 0], "C_z_mm": C[:, 1], "C_vy_mm_s": vC[:, 0], "C_vz_mm_s": vC[:, 1],
        "C_ay_mm_s2": aC[:, 0], "C_az_mm_s2": aC[:, 1],
        "IC_y_mm": ic[:, 0], "IC_z_mm": ic[:, 1],
        "contact_y_mm": contact_y, "contact_z_mm": contact_z,
        "newton_iterations": sol.newton_iters, "newton_residual_mm": sol.newton_resid, "cond_J": sol.cond_J,
    }
    return list(cols), np.column_stack(list(cols.values()))


def sweep_vs_travel(n: int = 301) -> tuple[list[str], np.ndarray]:
    """Quasi-static sweep: positions/angles as a function of travel only, plus the
    velocity ratios d(.)/ds (independent of how fast the wheel moves)."""
    s_vals = np.linspace(-g.S_AMP, g.S_AMP, n)
    q = np.array([g.TH2_0, g.TH3_0, g.TH4_0])
    rows = []
    # march outward from the design position so Newton always has a close guess
    order = np.argsort(np.abs(s_vals))
    out = {}
    for i in order:
        guess = out[min(out, key=lambda j: abs(s_vals[j] - s_vals[i]))][0] if out else q
        qi, _, _ = k.solve_position(s_vals[i], guess)
        dq_ds = np.linalg.solve(k.jacobian(qi), [0.0, 0.0, 1.0])   # velocity ratios
        out[i] = (qi, dq_ds)
    for i in range(n):
        qi, dq = out[i]
        C = g.A + g.L2 * np.array([np.cos(qi[0]), np.sin(qi[0])])
        W = C + g.P_CW * np.array([np.cos(qi[1] + g.BETA), np.sin(qi[1] + g.BETA)])
        D = C + g.L3 * np.array([np.cos(qi[1]), np.sin(qi[1])])
        ic = k.instant_centre(C, D)
        rows.append([s_vals[i], *np.degrees(qi), g.STATIC_CAMBER_DEG - np.degrees(qi[1] - g.TH3_0),
                     -np.degrees(dq[1]), W[0] - g.W0[0], W[0], W[1], D[0], D[1], *ic, *dq])
    cols = ["s_mm", "theta2_deg", "theta3_deg", "theta4_deg", "camber_deg", "camber_gain_deg_per_mm",
            "W_lateral_change_mm", "W_y_mm", "W_z_mm", "D_y_mm", "D_z_mm", "IC_y_mm", "IC_z_mm",
            "dtheta2_ds_rad_per_mm", "dtheta3_ds_rad_per_mm", "dtheta4_ds_rad_per_mm"]
    return cols, np.array(rows)


def write_csv(path: Path, cols, arr):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for row in arr:
            w.writerow([f"{v:.10g}" for v in row])


def extremum(name, t, x, unit):
    i, j = int(np.argmax(x)), int(np.argmin(x))
    return {"quantity": name, "unit": unit, "max": float(x[i]), "t_at_max_s": float(t[i]),
            "min": float(x[j]), "t_at_min_s": float(t[j])}


def summary(sol: k.Solution, sweep_cols, sweep) -> dict:
    t = sol.t
    sw = dict(zip(sweep_cols, sweep.T))
    i0 = int(np.argmin(np.abs(sw["s_mm"])))
    vmagW = np.linalg.norm(sol.vel["W"], axis=1); vmagD = np.linalg.norm(sol.vel["D"], axis=1)
    amagW = np.linalg.norm(sol.acc["W"], axis=1); amagD = np.linalg.norm(sol.acc["D"], axis=1)
    return {
        "design": g.design_summary(),
        "extrema_over_one_cycle": [
            extremum("wheel travel s", t, sol.s, "mm"),
            extremum("camber", t, sol.camber_deg, "deg"),
            extremum("W lateral position y_W", t, sol.pos["W"][:, 0], "mm"),
            extremum("W vertical position z_W", t, sol.pos["W"][:, 1], "mm"),
            extremum("D lateral position y_D", t, sol.pos["D"][:, 0], "mm"),
            extremum("D vertical position z_D", t, sol.pos["D"][:, 1], "mm"),
            extremum("|v_W|", t, vmagW, "mm/s"), extremum("|v_D|", t, vmagD, "mm/s"),
            extremum("|a_W|", t, amagW, "mm/s^2"), extremum("|a_D|", t, amagD, "mm/s^2"),
            extremum("v_W,y (lateral)", t, sol.vel["W"][:, 0], "mm/s"),
            extremum("v_D,y (lateral)", t, sol.vel["D"][:, 0], "mm/s"),
            extremum("omega3 upright", t, sol.qd[:, 1], "rad/s"),
            extremum("alpha3 upright", t, sol.qdd[:, 1], "rad/s^2"),
            extremum("omega2 LCA", t, sol.qd[:, 0], "rad/s"),
            extremum("omega4 UCA", t, sol.qd[:, 2], "rad/s"),
            extremum("theta2 LCA", t, np.degrees(sol.q[:, 0]), "deg"),
            extremum("theta4 UCA", t, np.degrees(sol.q[:, 2]), "deg"),
        ],
        "kinematic_curve_highlights": {
            "camber_at_full_bump_+75mm_deg": float(sw["camber_deg"][-1]),
            "camber_at_full_rebound_-75mm_deg": float(sw["camber_deg"][0]),
            "camber_gain_at_design_deg_per_mm": float(sw["camber_gain_deg_per_mm"][i0]),
            "camber_gain_at_design_deg_per_25mm": float(25 * sw["camber_gain_deg_per_mm"][i0]),
            "W_lateral_change_at_+75mm_mm": float(sw["W_lateral_change_mm"][-1]),
            "W_lateral_change_at_-75mm_mm": float(sw["W_lateral_change_mm"][0]),
        },
        "solver": {"max_newton_iterations": int(sol.newton_iters.max()),
                   "max_newton_residual_mm": float(sol.newton_resid.max()),
                   "cond_J_range": [float(sol.cond_J.min()), float(sol.cond_J.max())]},
    }


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    sol = run()
    cols, arr = timeseries_table(sol)
    write_csv(DATA / "kinematics_timeseries.csv", cols, arr)
    scols, sweep = sweep_vs_travel()
    write_csv(DATA / "kinematic_curves_vs_travel.csv", scols, sweep)
    summ = summary(sol, scols, sweep)
    (DATA / "summary.json").write_text(json.dumps(summ, indent=2))
    g.export_json(DATA / "design_geometry.json")
    print(json.dumps(summ["kinematic_curve_highlights"], indent=2))
    print(json.dumps(summ["solver"], indent=2))
    return sol


if __name__ == "__main__":
    main()
