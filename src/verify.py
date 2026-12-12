"""
verify.py -- verification of the kinematic model, the CAD model and the animation pipeline.

Every check prints its measured value, the tolerance and PASS/FAIL, and the full
record is written to results/verification/verification_report.{json,md}
together with results/verification/fig09_verification.png.

Checks
  V01 design position reproduced at s = 0
  V02 constraint (loop-closure + input) residuals
  V03 link lengths / rigid distances constant (|AC|, |CD|, |BD|, |CW|, |DW|)
  V04 joint D connected: D from LCA+upright path == D from UCA path
  V05 prescribed input tracked: z_W - z_W0 - s(t)
  V06 velocities vs central finite differences of positions (C, D, W)
  V07 accelerations vs central finite differences of velocities, and 2nd differences of positions
  V08 angular velocity / acceleration vs finite differences of the angles
  V09 two-path consistency of v_D and a_D (via upright vs via UCA)
  V10 rigid-body condition (v_D - v_W) . (D - W) = 0
  V11 instant center: v_P = w3 x (P - IC) for P = W, D, C
  V12 independent closed-form four-bar (circle intersection) reproduces th3, th4
  V13 symbolic (SymPy) Jacobian and gamma == hand-coded ones
  V14 solver health: Newton iterations, Jacobian condition number (no toggle/singularity)
  V15 periodicity: state at t = 0 and t = T identical
  V16 CAD hard points read back from STEP geometry == geometry.py
  V17 animation transforms map CAD hard points onto solver points
  V18 tire mesh touches the shaker pad (mesh-level contact) in every frame
  V19 coil-over (visual only) clears the arms over the full travel
  V20 control-arm meshes stay inside the rim barrel (no arm/rim interference) over the full travel
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geometry as g          # noqa: E402
import kinematics as k        # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "verification"
RESULTS = []


def record(cid, name, value, tol, unit, passed=None, note=""):
    passed = bool(value <= tol) if passed is None else bool(passed)
    RESULTS.append({"id": cid, "check": name, "measured": float(value), "tolerance": float(tol),
                    "unit": unit, "result": "PASS" if passed else "FAIL", "note": note})
    print(f"{cid}  {'PASS' if passed else 'FAIL'}  {name}: {value:.3e} {unit} (tol {tol:.1e}) {note}")


def nrm(a):
    return np.linalg.norm(a, axis=-1)


# ---------------------------------------------------------------------------
def check_kinematics():
    t = k.default_time()
    sol = k.solve(t)
    P, V, A = sol.pos, sol.vel, sol.acc

    # V01
    i0 = 0
    err = max(np.max(np.abs(P[n][i0] - g.P(n))) for n in "CDW")
    record("V01", "design hard points reproduced at s = 0", err, 1e-9, "mm")

    # V02
    res = max(np.max(np.abs(k.phi(sol.q[i], sol.s[i]))) for i in range(len(t)))
    record("V02", "max constraint residual |Phi|", res, 1e-9, "mm")

    # V03
    lens = {"|AC| - L2": nrm(P["C"] - g.A) - g.L2, "|CD| - L3": nrm(P["D"] - P["C"]) - g.L3,
            "|BD| - L4": nrm(P["D"] - g.B) - g.L4, "|CW| - p": nrm(P["W"] - P["C"]) - g.P_CW,
            "|DW| - |DW|0": nrm(P["W"] - P["D"]) - g.P_DW}
    worst = max(np.max(np.abs(v)) for v in lens.values())
    record("V03", "link lengths & rigid distances constant (worst of 5)", worst, 1e-9, "mm",
           note="; ".join(f"{kk}: {np.max(np.abs(v)):.1e}" for kk, v in lens.items()))

    # V04
    record("V04", "joint D connected (LCA+upright path vs UCA path)",
           np.max(nrm(P["D"] - P["D_via_UCA"])), 1e-9, "mm")

    # V05
    record("V05", "input tracked: z_W - z_W0 - s(t)", np.max(np.abs(P["W"][:, 1] - g.W0[1] - sol.s)), 1e-9, "mm")

    # V06-V08 finite differences on an independent fine grid
    h = 1e-4
    tc = np.linspace(0.01, 0.99, 50)
    sp, s0, sm = k.solve(tc + h), k.solve(tc), k.solve(tc - h)
    fd_rows = {}
    for n in "CDW":
        v_fd = (sp.pos[n] - sm.pos[n]) / (2 * h)
        a_fd_v = (sp.vel[n] - sm.vel[n]) / (2 * h)
        a_fd_p = (sp.pos[n] - 2 * s0.pos[n] + sm.pos[n]) / h ** 2
        fd_rows[n] = (np.max(nrm(v_fd - s0.vel[n])) / np.max(nrm(s0.vel[n])),
                      np.max(nrm(a_fd_v - s0.acc[n])) / np.max(nrm(s0.acc[n])),
                      np.max(nrm(a_fd_p - s0.acc[n])) / np.max(nrm(s0.acc[n])))
    record("V06", "velocity vs central FD of position (worst of C, D, W, relative)",
           max(r[0] for r in fd_rows.values()), 1e-6, "-",
           note="; ".join(f"{n}: {r[0]:.1e}" for n, r in fd_rows.items()))
    record("V07a", "acceleration vs central FD of velocity (relative)",
           max(r[1] for r in fd_rows.values()), 1e-6, "-",
           note="; ".join(f"{n}: {r[1]:.1e}" for n, r in fd_rows.items()))
    record("V07b", "acceleration vs 2nd difference of position (relative)",
           max(r[2] for r in fd_rows.values()), 1e-5, "-",
           note="; ".join(f"{n}: {r[2]:.1e}" for n, r in fd_rows.items()))
    w_fd = (sp.q - sm.q) / (2 * h); al_fd = (sp.qd - sm.qd) / (2 * h)
    record("V08a", "angular velocities vs FD of angles (relative)",
           np.max(np.abs(w_fd - s0.qd)) / np.max(np.abs(s0.qd)), 1e-6, "-")
    record("V08b", "angular accelerations vs FD of angular velocities (relative)",
           np.max(np.abs(al_fd - s0.qdd)) / np.max(np.abs(s0.qdd)), 1e-6, "-")

    # V09
    record("V09a", "v_D via upright == v_D via UCA", np.max(nrm(V["D"] - V["D_via_UCA"])), 1e-9, "mm/s")
    record("V09b", "a_D via upright == a_D via UCA", np.max(nrm(A["D"] - A["D_via_UCA"])), 1e-8, "mm/s^2")

    # V10
    rig = np.abs(np.sum((V["D"] - V["W"]) * (P["D"] - P["W"]), axis=1))
    record("V10", "rigid body: (v_D - v_W).(D - W) = 0", np.max(rig), 1e-7, "mm^2/s")

    # V11
    errs = []
    for i in range(len(t)):
        ic = k.instant_centre(P["C"][i], P["D"][i])
        for n in "WDC":
            errs.append(np.linalg.norm(V[n][i] - k.cross_x(sol.qd[i, 1], P[n][i] - ic)))
    record("V11", "instant center: v_P = w3 x (P - IC) for W, D, C", max(errs), 1e-7, "mm/s")

    # V12
    e3 = e4 = 0.0
    for i in range(len(t)):
        th3, th4, _ = k.fourbar_closed_form(sol.q[i, 0])
        e3 = max(e3, abs(th3 - sol.q[i, 1])); e4 = max(e4, abs(th4 - sol.q[i, 2]))
    record("V12", "closed-form four-bar reproduces th3, th4", max(e3, e4), 1e-10, "rad")

    # V14
    record("V14a", "max Newton iterations per step", sol.newton_iters.max(), 6, "iter")
    record("V14b", "max Jacobian condition number (singular -> inf)", sol.cond_J.max(), 50, "-",
           note=f"range {sol.cond_J.min():.3f} .. {sol.cond_J.max():.3f}")

    # V15
    sT = k.solve(np.array([0.0, g.T_END]))
    record("V15", "periodicity |q(0)-q(T)| + |qd(0)-qd(T)|",
           np.max(np.abs(sT.q[0] - sT.q[1])) + np.max(np.abs(sT.qd[0] - sT.qd[1])), 1e-9, "rad, rad/s")
    coarse = k.solve(np.linspace(0, g.T_END, 5))       # dt = 0.25 s (very coarse)
    ref = np.array([k.solve(np.array([tt])).q[0] for tt in np.linspace(0, g.T_END, 5)])
    record("V15b", "coarse time grid (dt = 0.25 s) gives same q as independent solves", np.max(np.abs(coarse.q - ref)),
           1e-10, "rad", note="each time step is an exact position solve, so there is no time-integration error")
    return sol, (tc, s0, sp, sm, h), lens


def check_symbolic():
    import derive_symbolic as ds
    r = ds.numeric_check()
    record("V13a", "SymPy Jacobian == kinematics.jacobian", r["max_abs_diff_J"], 1e-9, "mm")
    record("V13b", "SymPy gamma == kinematics.accel_rhs", r["max_abs_diff_gamma"], 1e-7, "mm/s^2")
    ok = r["rigid_body_velocity_identity_zero"] and r["rigid_body_acceleration_identity_zero"]
    record("V13c", "d/dt of W(q) == rigid-body formulas (symbolic identity)", 0.0 if ok else 1.0, 0.0, "-", passed=ok)


# ---------------------------------------------------------------------------
def check_cad():
    try:
        import cadquery as cq
        from OCP.BRepAdaptor import BRepAdaptor_Surface
        from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Sphere
    except ImportError:
        print("V16  SKIPPED (cadquery not installed)"); return None

    def surfaces(fname):
        shp = cq.importers.importStep(str(ROOT / "cad" / "step" / fname)).val()
        sph, cyl = [], []
        for f in shp.Faces():
            ad = BRepAdaptor_Surface(f.wrapped)
            if ad.GetType() == GeomAbs_Sphere:
                s = ad.Sphere(); c = s.Location(); sph.append((s.Radius(), np.array([c.X(), c.Y(), c.Z()])))
            elif ad.GetType() == GeomAbs_Cylinder:
                c = ad.Cylinder(); ax = c.Axis(); lo, d = ax.Location(), ax.Direction()
                cyl.append((c.Radius(), np.array([lo.X(), lo.Y(), lo.Z()]), np.array([d.X(), d.Y(), d.Z()])))
        return sph, cyl

    def axis_yz(cyls, radius, direction):
        """(y, z) where cylinders of given radius with axis // direction pierce the x = 0 plane."""
        hits = [(p, d) for r, p, d in cyls if abs(r - radius) < 1e-6 and abs(abs(d @ direction) - 1) < 1e-9]
        p, d = hits[0]
        if abs(direction[0]) > 0.5:      # axis along x: (y, z) directly
            return np.array([p[1], p[2]]), len(hits)
        return np.array([p[0], p[2]]), len(hits)   # axis along y: report (x, z)

    found = {}
    up_s, _ = surfaces("upright.step")
    found["C (upright ball, r=16)"] = [c for r, c in up_s if abs(r - 16.0) < 1e-6][0]
    found["D (upright ball, r=15)"] = [c for r, c in up_s if abs(r - 15.0) < 1e-6][0]
    lca_s, lca_c = surfaces("lower_control_arm.step")
    found["C (LCA socket, r=16.5)"] = [c for r, c in lca_s if abs(r - 16.5) < 1e-6][0]
    uca_s, uca_c = surfaces("upper_control_arm.step")
    found["D (UCA socket, r=15.5)"] = [c for r, c in uca_s if abs(r - 15.5) < 1e-6][0]
    A_cad, nA = axis_yz(lca_c, 8.5, np.array([1.0, 0, 0]))
    B_cad, nB = axis_yz(uca_c, 7.5, np.array([1.0, 0, 0]))
    _, tyre_c = surfaces("tyre.step")
    hits = [(p, d) for r, p, d in tyre_c if abs(r - g.RIM_BEAD_RADIUS) < 1e-6]
    p_t, d_t = hits[0]
    errs = {
        "C ball (upright)": np.linalg.norm(found["C (upright ball, r=16)"] - g.P3("C")),
        "D ball (upright)": np.linalg.norm(found["D (upright ball, r=15)"] - g.P3("D")),
        "C socket (LCA)": np.linalg.norm(found["C (LCA socket, r=16.5)"] - g.P3("C")),
        "D socket (UCA)": np.linalg.norm(found["D (UCA socket, r=15.5)"] - g.P3("D")),
        "A bushing axis (LCA)": np.linalg.norm(A_cad - g.A),
        "B bushing axis (UCA)": np.linalg.norm(B_cad - g.B),
        "tire axis through W (x, z)": np.hypot(p_t[0], p_t[2] - g.W0[1]),
        "tire axis direction // y": 1 - abs(d_t[1]),
    }
    Lcad = {"L2 (CAD)": np.linalg.norm(found["C (LCA socket, r=16.5)"][1:] - A_cad),
            "L4 (CAD)": np.linalg.norm(found["D (UCA socket, r=15.5)"][1:] - B_cad),
            "L3 (CAD)": np.linalg.norm(found["D (upright ball, r=15)"] - found["C (upright ball, r=16)"])}
    errs.update({"L2 CAD - model": abs(Lcad["L2 (CAD)"] - g.L2), "L4 CAD - model": abs(Lcad["L4 (CAD)"] - g.L4),
                 "L3 CAD - model": abs(Lcad["L3 (CAD)"] - g.L3)})
    record("V16", "CAD (STEP read-back) hard points & link lengths == geometry.py", max(errs.values()), 1e-6, "mm",
           note="; ".join(f"{kk}: {v:.1e}" for kk, v in errs.items()))
    return {"errors": errs, "lengths_from_cad": Lcad}


def check_animation_pipeline(sol):
    import animate
    errs, contact = [], []
    try:
        import pyvista as pv
        tyre = pv.read(ROOT / "cad" / "stl" / "tyre.stl")
        tyre_pts = np.c_[tyre.points, np.ones(tyre.n_points)]
    except Exception as e:   # pragma: no cover
        tyre_pts = None; print("tire mesh not loaded:", e)
    for i in range(0, len(sol.t), 4):
        T = animate.body_transforms(sol, i)
        h = lambda name: np.r_[g.P3(name), 1.0]
        errs += [np.linalg.norm((T["LCA"] @ h("C"))[1:3] - sol.pos["C"][i]),
                 np.linalg.norm((T["UCA"] @ h("D"))[1:3] - sol.pos["D"][i]),
                 np.linalg.norm((T["upright"] @ h("C"))[1:3] - sol.pos["C"][i]),
                 np.linalg.norm((T["upright"] @ h("D"))[1:3] - sol.pos["D"][i]),
                 np.linalg.norm((T["upright"] @ h("W"))[1:3] - sol.pos["W"][i])]
        if tyre_pts is not None:
            zmin = (T["upright"] @ tyre_pts.T)[2].min()
            contact.append(zmin - T["rig_pad"][2, 3])          # + gap, - penetration
    record("V17", "animation transforms map CAD hard points onto solver points", max(errs), 1e-9, "mm")
    if contact:
        c = np.array(contact)
        record("V18", "tire mesh vs shaker pad: max |gap or penetration|", np.max(np.abs(c)), 0.5, "mm",
               note=f"range {c.min():+.3f} .. {c.max():+.3f} mm (STL tessellation tolerance 0.25 mm)")


def check_rim_clearance(sol):
    """Arms move relative to the wheel. Express LCA/UCA mesh vertices in wheel axes each
    frame; any vertex lying axially inside the rim (|u| <= rim width/2) must stay radially
    inside the barrel inner radius.  Reports the minimum radial margin (mesh level)."""
    import animate
    import pyvista as pv
    meshes = {}
    for n in ("lower_control_arm", "upper_control_arm"):
        pts = np.asarray(pv.read(ROOT / "cad" / "stl" / f"{n}.stl").points)
        meshes[n] = np.c_[pts, np.ones(len(pts))]
    body = {"lower_control_arm": "LCA", "upper_control_arm": "UCA"}
    margin = {n: np.inf for n in meshes}
    for i in range(0, len(sol.t), 2):
        T = animate.body_transforms(sol, i)
        T_wheel_inv = np.linalg.inv(T["upright"])          # world -> design pose of the wheel group
        for n, pts in meshes.items():
            local = (T_wheel_inv @ T[body[n]] @ pts.T).T[:, :3]   # vertices in the wheel's design pose
            u = local[:, 1] - g.W0[0]                               # axial (along spin axis y)
            r = np.hypot(local[:, 0], local[:, 2] - g.W0[1])        # radial from spin axis
            inside = np.abs(u) <= g.RIM_WIDTH / 2
            if inside.any():
                margin[n] = min(margin[n], g.RIM_BARREL_INNER_R - r[inside].max())
    m = min(margin.values())
    record("V20", "control arms vs rim barrel: min radial clearance over travel (pass if > 0)", m, 0.0, "mm",
           passed=m > 0, note="; ".join(f"{n}: {v:.1f} mm" for n, v in margin.items()))


def check_coilover_clearance(sol):
    def segdist(p1, q1, p2, q2, n=300):
        a = np.linspace(0, 1, n)[:, None]
        P = p1 + a * (q1 - p1); Q = p2 + a * (q2 - p2)
        return np.min(np.linalg.norm(P[:, None, :] - Q[None, :, :], axis=2))
    to3 = lambda yz, x=0.0: np.array([x, yz[0], yz[1]])
    import animate
    c = animate.COIL
    mins = {"spring vs UCA legs": np.inf, "damper body vs LCA legs": np.inf, "spring vs LCA legs": np.inf}
    for i in range(0, len(sol.t), 5):
        E = to3(sol.pos["E"][i]); F = to3(g.COILOVER_F); ax = (F - E) / np.linalg.norm(F - E)
        p0, p1 = E + ax * c["perch_offset"], F - ax * c["top_seat_offset"]
        for xb in g.UCA_BUSHING_X:
            mins["spring vs UCA legs"] = min(mins["spring vs UCA legs"], segdist(p0, p1, to3(g.B, xb), to3(sol.pos["D"][i]))
                                             - (g.SPRING_MEAN_RADIUS + g.SPRING_WIRE_RADIUS) - 12)
        for xb in g.LCA_BUSHING_X:
            leg = (to3(g.A, xb), to3(sol.pos["C"][i]))
            mins["damper body vs LCA legs"] = min(mins["damper body vs LCA legs"],
                                                  segdist(E, E + ax * c["body_len"], *leg) - c["body_r"] - 14)
            mins["spring vs LCA legs"] = min(mins["spring vs LCA legs"],
                                             segdist(p0, p1, *leg) - (g.SPRING_MEAN_RADIUS + g.SPRING_WIRE_RADIUS) - 14)
    m = min(mins.values())
    record("V19", "coil-over (visual only) minimum clearance to arms (pass if > 0)", m, 0.0, "mm",
           passed=m > 0, note="; ".join(f"{kk}: {v:.1f} mm" for kk, v in mins.items()))


# ---------------------------------------------------------------------------
def make_figure(sol, fd, lens):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tc, s0, sp, sm, h = fd
    BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "font.size": 9})
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
    ax = axs[0]
    for (name, v), c in zip(list(lens.items())[:3], (BLUE, ORANGE, AQUA)):
        ax.semilogy(sol.t, np.abs(v) + 1e-17, color=c, lw=1.5, label=name)
    ax.set_title("Link-length error |ℓ(t) − ℓ₀|", loc="left", fontweight="bold")
    ax.set_xlabel("time [s]"); ax.set_ylabel("mm (log)"); ax.legend(frameon=False, fontsize=8)
    ax = axs[1]
    for n, c in (("W", BLUE), ("D", ORANGE)):
        e = nrm((sp.pos[n] - sm.pos[n]) / (2 * h) - s0.vel[n])
        ax.semilogy(tc, e, color=c, lw=1.5, label=f"{n}")
    ax.set_title("|v_analytic − v_finite-difference|", loc="left", fontweight="bold")
    ax.set_xlabel("time [s]"); ax.set_ylabel("mm/s (log)"); ax.legend(frameon=False, fontsize=8)
    ax = axs[2]
    for n, c in (("W", BLUE), ("D", ORANGE)):
        e = nrm((sp.vel[n] - sm.vel[n]) / (2 * h) - s0.acc[n])
        ax.semilogy(tc, e, color=c, lw=1.5, label=f"{n}")
    ax.set_title("|a_analytic − a_finite-difference|", loc="left", fontweight="bold")
    ax.set_xlabel("time [s]"); ax.set_ylabel("mm/s² (log)"); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig09_verification.png", dpi=150, facecolor="white")
    plt.close(fig)


def write_reports(cad_info):
    n_fail = sum(r["result"] == "FAIL" for r in RESULTS)
    (OUT / "verification_report.json").write_text(json.dumps(
        {"n_checks": len(RESULTS), "n_failed": n_fail, "checks": RESULTS, "cad_readback": cad_info},
        indent=2, default=float))
    lines = ["# Verification report (auto-generated by `src/verify.py`)", "",
             f"**{len(RESULTS) - n_fail} / {len(RESULTS)} checks passed.**", "",
             "| ID | Check | Measured | Tolerance | Unit | Result |", "|---|---|---|---|---|---|"]
    for r in RESULTS:
        cell = lambda x: str(x).replace("|", "\\|")      # a bare | would split the Markdown table cell
        lines.append(f"| {r['id']} | {cell(r['check'])} | {r['measured']:.3e} | {r['tolerance']:.1e} | {cell(r['unit'])} | {r['result']} |")
    lines += ["", "## Details", ""]
    for r in RESULTS:
        if r["note"]:
            lines.append(f"- **{r['id']}**: {r['note']}".replace("|", "\\|"))
    if cad_info:
        lines += ["", "## Link lengths measured from the STEP files", ""]
        for kk, v in cad_info["lengths_from_cad"].items():
            lines.append(f"- {kk} = {v:.6f} mm")
    (OUT / "verification_report.md").write_text("\n".join(lines) + "\n")
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed -> {OUT}")
    return n_fail


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sol, fd, lens = check_kinematics()
    check_symbolic()
    cad_info = check_cad()
    check_animation_pipeline(sol)
    check_coilover_clearance(sol)
    check_rim_clearance(sol)
    make_figure(sol, fd, lens)
    return write_reports(cad_info)


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
