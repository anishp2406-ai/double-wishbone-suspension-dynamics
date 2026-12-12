"""
kinematics.py -- planar rigid-body kinematics of the double-wishbone corner.

Model: a planar four-bar linkage in the y-z (front-view) plane
    link 1 : chassis A-B        (fixed, ground)
    link 2 : lower control arm A-C   angle th2
    link 3 : upright C-D  (+ hub, brake disc, wheel, tire)  angle th3
    link 4 : upper control arm B-D   angle th4
All angles are measured from +y towards +z, i.e. positive = rotation about +x.

Generalized coordinates   q = [th2, th3, th4]^T          (1 degree of freedom)
Prescribed input          z_W(t) = z_W0 + s(t)          (wheel-center travel)

Constraint (loop-closure + input) equations Phi(q, t) = 0:
    Phi1 = L2 cos th2 + L3 cos th3 - L4 cos th4 - (yB - yA)
    Phi2 = L2 sin th2 + L3 sin th3 - L4 sin th4 - (zB - zA)
    Phi3 = zA + L2 sin th2 + p sin(th3 + beta) - z_W0 - s(t)
p = |CW| and beta = fixed angle of C->W relative to C->D inside the upright.

Position     : Newton-Raphson  q_{k+1} = q_k - J^-1 Phi
Velocity     : J qdot  = [0, 0, sdot]^T
Acceleration : J qddot = gamma  (see accel_rhs)
Point kinematics then follow from the rigid-body relations
    v_P = v_O + w x r_{P/O},   a_P = a_O + alpha x r_{P/O} - w^2 r_{P/O}
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import geometry as g


# ---------------------------------------------------------------------------
# Input motion
# ---------------------------------------------------------------------------
def input_motion(t: np.ndarray, amp: float = g.S_AMP, f: float = g.F_HZ):
    """s, sdot, sddot of the prescribed wheel-center travel (mm, mm/s, mm/s^2)."""
    w = 2.0 * np.pi * f
    return amp * np.sin(w * t), amp * w * np.cos(w * t), -amp * w ** 2 * np.sin(w * t)


# ---------------------------------------------------------------------------
# Constraint equations, Jacobian and acceleration right-hand side
# ---------------------------------------------------------------------------
def phi(q: np.ndarray, s: float) -> np.ndarray:
    th2, th3, th4 = q
    return np.array([
        g.L2 * np.cos(th2) + g.L3 * np.cos(th3) - g.L4 * np.cos(th4) - (g.B[0] - g.A[0]),
        g.L2 * np.sin(th2) + g.L3 * np.sin(th3) - g.L4 * np.sin(th4) - (g.B[1] - g.A[1]),
        g.A[1] + g.L2 * np.sin(th2) + g.P_CW * np.sin(th3 + g.BETA) - g.W0[1] - s,
    ])


def jacobian(q: np.ndarray) -> np.ndarray:
    """J = d Phi / d q (3 x 3)."""
    th2, th3, th4 = q
    return np.array([
        [-g.L2 * np.sin(th2), -g.L3 * np.sin(th3), g.L4 * np.sin(th4)],
        [g.L2 * np.cos(th2), g.L3 * np.cos(th3), -g.L4 * np.cos(th4)],
        [g.L2 * np.cos(th2), g.P_CW * np.cos(th3 + g.BETA), 0.0],
    ])


def accel_rhs(q: np.ndarray, qd: np.ndarray, sdd: float) -> np.ndarray:
    """gamma such that J qddot = gamma (second time-derivative of Phi = 0)."""
    th2, th3, th4 = q
    w2, w3, w4 = qd
    return np.array([
        g.L2 * np.cos(th2) * w2 ** 2 + g.L3 * np.cos(th3) * w3 ** 2 - g.L4 * np.cos(th4) * w4 ** 2,
        g.L2 * np.sin(th2) * w2 ** 2 + g.L3 * np.sin(th3) * w3 ** 2 - g.L4 * np.sin(th4) * w4 ** 2,
        sdd + g.L2 * np.sin(th2) * w2 ** 2 + g.P_CW * np.sin(th3 + g.BETA) * w3 ** 2,
    ])


def branch_sign(q: np.ndarray) -> float:
    """Assembly mode of the four-bar: sign of (C->D) x (B->D).  Must stay equal to the design value."""
    th2, th3, th4 = q
    e3 = np.array([np.cos(th3), np.sin(th3)]); e4 = np.array([np.cos(th4), np.sin(th4)])
    return float(np.sign(e3[0] * e4[1] - e3[1] * e4[0]))


def check_branch(q: np.ndarray) -> None:
    if branch_sign(q) != branch_sign(np.array([TH2_0_, TH3_0_, TH4_0_])) or not (-np.pi / 2 < q[0] < np.pi / 2):
        raise RuntimeError(f"solution left the design assembly branch: q = {np.degrees(q)} deg")


TH2_0_, TH3_0_, TH4_0_ = g.TH2_0, g.TH3_0, g.TH4_0


def solve_position(s: float, q_guess: np.ndarray, tol: float = 1e-12, max_iter: int = 50):
    """Newton-Raphson on Phi(q) = 0. Returns q, iterations, final residual norm."""
    q = np.array(q_guess, dtype=float)
    for it in range(1, max_iter + 1):
        r = phi(q, s)
        dq = np.linalg.solve(jacobian(q), -r)
        q += dq
        if np.max(np.abs(dq)) < tol:
            return q, it, float(np.max(np.abs(phi(q, s))))
    raise RuntimeError(f"Newton-Raphson did not converge for s = {s} mm")


# ---------------------------------------------------------------------------
# Rigid-body helpers (planar: angular velocity is along +x, vectors are (y, z))
# ---------------------------------------------------------------------------
def cross_x(w, r):
    """(w x_hat) x r  for r = (y, z)  ->  w * (-r_z, r_y).  Works on arrays."""
    r = np.asarray(r)
    return np.stack([-w * r[..., 1], w * r[..., 0]], axis=-1)


def unit(th):
    return np.stack([np.cos(th), np.sin(th)], axis=-1)


# ---------------------------------------------------------------------------
# Full time-history solution
# ---------------------------------------------------------------------------
@dataclass
class Solution:
    t: np.ndarray
    s: np.ndarray
    sd: np.ndarray
    sdd: np.ndarray
    q: np.ndarray        # (N,3) th2, th3, th4         [rad]
    qd: np.ndarray       # (N,3) w2, w3, w4            [rad/s]
    qdd: np.ndarray      # (N,3) alpha2, alpha3, alpha4 [rad/s^2]
    pos: dict = field(default_factory=dict)   # point -> (N,2) [mm]
    vel: dict = field(default_factory=dict)   # point -> (N,2) [mm/s]
    acc: dict = field(default_factory=dict)   # point -> (N,2) [mm/s^2]
    newton_iters: np.ndarray = None
    newton_resid: np.ndarray = None
    cond_J: np.ndarray = None

    # upright orientation ---------------------------------------------------
    @property
    def phi_upright(self):          # rotation of the upright from design [rad]
        return self.q[:, 1] - g.TH3_0

    @property
    def camber_deg(self):           # + = top of wheel outboard (left wheel, ISO)
        return g.STATIC_CAMBER_DEG - np.degrees(self.phi_upright)

    @property
    def camber_rate_deg_per_mm(self):   # d(camber)/ds, geometric camber gain
        return -np.degrees(self.qd[:, 1]) / np.where(np.abs(self.sd) > 1e-9, self.sd, np.nan)


def solve(t: np.ndarray, amp: float = g.S_AMP, f: float = g.F_HZ) -> Solution:
    s, sd, sdd = input_motion(t, amp, f)
    n = len(t)
    q = np.zeros((n, 3)); qd = np.zeros((n, 3)); qdd = np.zeros((n, 3))
    iters = np.zeros(n, int); resid = np.zeros(n); cond = np.zeros(n)
    guess = np.array([g.TH2_0, g.TH3_0, g.TH4_0])
    for i in range(n):
        q[i], iters[i], resid[i] = solve_position(s[i], guess)
        check_branch(q[i])
        J = jacobian(q[i])
        cond[i] = np.linalg.cond(J)
        qd[i] = np.linalg.solve(J, np.array([0.0, 0.0, sd[i]]))
        qdd[i] = np.linalg.solve(J, accel_rhs(q[i], qd[i], sdd[i]))
        # first-order predictor for the next step, only when the step is small;
        # a large jump could land Newton on the other assembly branch of the four-bar
        guess = q[i].copy()
        if i + 1 < n:
            step = qd[i] * (t[i + 1] - t[i])
            if np.max(np.abs(step)) < 0.05:
                guess += step

    sol = Solution(t, s, sd, sdd, q, qd, qdd, newton_iters=iters, newton_resid=resid, cond_J=cond)
    point_kinematics(sol)
    return sol


def point_kinematics(sol: Solution) -> None:
    """Positions, velocities, accelerations of C, D, W (and coil-over eye E)
    from the joint angles using rigid-body relations, link by link."""
    th2, th3, th4 = sol.q.T
    w2, w3, w4 = sol.qd.T
    a2, a3, a4 = sol.qdd.T
    n = len(sol.t)
    A = np.tile(g.A, (n, 1)); B = np.tile(g.B, (n, 1))

    # --- LCA (link 2) rotates about fixed A ---------------------------------
    rCA = g.L2 * unit(th2)
    C = A + rCA
    vC = cross_x(w2, rCA)                                   # v_C = w2 x r_C/A
    aC = cross_x(a2, rCA) - (w2 ** 2)[:, None] * rCA        # a_C = alpha2 x r - w2^2 r

    # --- upright (link 3): translation of C + rotation w3 ---------------------
    rDC = g.L3 * unit(th3)
    rWC = g.P_CW * unit(th3 + g.BETA)
    D = C + rDC
    W = C + rWC
    vD = vC + cross_x(w3, rDC)
    vW = vC + cross_x(w3, rWC)
    aD = aC + cross_x(a3, rDC) - (w3 ** 2)[:, None] * rDC
    aW = aC + cross_x(a3, rWC) - (w3 ** 2)[:, None] * rWC

    # --- UCA (link 4) about fixed B (used for cross-checking D) ---------------
    rDB = g.L4 * unit(th4)
    D_uca = B + rDB
    vD_uca = cross_x(w4, rDB)
    aD_uca = cross_x(a4, rDB) - (w4 ** 2)[:, None] * rDB

    # --- coil-over lower eye E is a point fixed on the LCA (visual only) -----
    rE0 = g.COILOVER_E0 - g.A
    rE = np.stack([np.cos(th2 - g.TH2_0) * rE0[0] - np.sin(th2 - g.TH2_0) * rE0[1],
                   np.sin(th2 - g.TH2_0) * rE0[0] + np.cos(th2 - g.TH2_0) * rE0[1]], axis=-1)
    E = A + rE

    sol.pos = {"A": A, "B": B, "C": C, "D": D, "W": W, "D_via_UCA": D_uca, "E": E}
    sol.vel = {"C": vC, "D": vD, "W": vW, "D_via_UCA": vD_uca}
    sol.acc = {"C": aC, "D": aD, "W": aW, "D_via_UCA": aD_uca}


# ---------------------------------------------------------------------------
# Homogeneous transforms of the body frames attached to the upright
# ---------------------------------------------------------------------------
def rot_x(phi: float) -> np.ndarray:
    c, s = np.cos(phi), np.sin(phi)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def T_G_body(origin_yz, phi) -> np.ndarray:
    """4x4 transform  {G} <- {body frame}, body frame origin at origin_yz,
    orientation R_x(phi) (both {W} and {D} frames are parallel to the upright frame)."""
    T = np.eye(4)
    T[:3, :3] = rot_x(phi)
    T[:3, 3] = [0.0, origin_yz[0], origin_yz[1]]
    return T


def T_rigid_about(pivot0_yz, pivot_yz, dphi) -> np.ndarray:
    """4x4 transform that moves a body from its design pose to the current pose:
    rotate by dphi about its design pivot, then translate the pivot to pivot_yz.
    Used by the animation to move the CAD meshes."""
    T1 = np.eye(4); T1[:3, 3] = [0, -pivot0_yz[0], -pivot0_yz[1]]
    R = np.eye(4); R[:3, :3] = rot_x(dphi)
    T2 = np.eye(4); T2[:3, 3] = [0, pivot_yz[0], pivot_yz[1]]
    return T2 @ R @ T1


# ---------------------------------------------------------------------------
# Independent closed-form check: given th2, intersect circles (C,L3) & (B,L4)
# ---------------------------------------------------------------------------
def fourbar_closed_form(th2: float):
    C = g.A + g.L2 * np.array([np.cos(th2), np.sin(th2)])
    d_vec = g.B - C
    d = np.linalg.norm(d_vec)
    a = (g.L3 ** 2 - g.L4 ** 2 + d ** 2) / (2 * d)
    h = np.sqrt(g.L3 ** 2 - a ** 2)
    base = C + a * d_vec / d
    perp = np.array([-d_vec[1], d_vec[0]]) / d
    cands = [base + h * perp, base - h * perp]
    # assembly branch: the one closest to the design upper ball joint
    D = min(cands, key=lambda p: np.linalg.norm(p - g.D0))
    th3 = np.arctan2(*(D - C)[::-1])
    th4 = np.arctan2(*(D - g.B)[::-1])
    return th3, th4, D


def instant_centre(C, D):
    """Instantaneous center of zero velocity of the upright = intersection of
    the LCA line (A-C) and UCA line (B-D)  (Kennedy / Aronhold theorem)."""
    return g.line_intersection(g.A, np.asarray(C), g.B, np.asarray(D))


def tyre_lowest_point(W, phi):
    """Lowest point of the rigid CAD tire (flat tread of half-width b, radius R) when the
    upright is rotated by phi.  In upright axes the tread edge is at  -R z_U +/- b y_U, with
    y_U = (cos phi, sin phi) and z_U = (-sin phi, cos phi) in (y, z); the lower edge gives
        z = z_W - R cos(phi) - b |sin(phi)|,   y = y_W + R sin(phi) - sign(phi) b cos(phi).
    Used only to place the shaker pad in the animation (visual contact)."""
    W = np.asarray(W, float); phi = np.asarray(phi, float)
    b = g.TYRE_WIDTH / 2 - g.TYRE_SHOULDER_FILLET
    R = g.TYRE_RADIUS
    y = W[..., 0] + R * np.sin(phi) - np.sign(phi) * b * np.cos(phi)
    z = W[..., 1] - R * np.cos(phi) - b * np.abs(np.sin(phi))
    return np.stack([y, z], axis=-1)


def default_time() -> np.ndarray:
    return np.linspace(0.0, g.T_END, g.N_STEPS)
