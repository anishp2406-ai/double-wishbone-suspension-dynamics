"""
geometry.py -- SINGLE SOURCE OF TRUTH for every dimension in the project.

The CAD model (cad/build_cad.py), the kinematic solver (src/kinematics.py),
the plots and the 3D animation all import their numbers from this file, so the
deliverables cannot drift apart.

Units: millimeters (mm), radians internally, degrees only for reporting.

Global / chassis frame {G}  (ISO 8855 vehicle axes)
    origin : vehicle center-line (y = 0), ground plane (z = 0) at static ride
             height, in the transverse plane of the front axle (x = 0)
    x      : forward
    y      : to the LEFT  -> for the modeled LEFT-FRONT corner, +y is OUTBOARD
    z      : up
    Seen from in front of the car (looking rearward), +y points to the viewer's
    right, +z up and +x out of the page, so a positive rotation about +x is
    counter-clockwise in every "front view" figure.

The chassis is held fixed (kinematics & compliance rig assumption); the wheel is
moved vertically by a shaker pad under the tire.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# 1. Suspension hard points, static design position (y, z) in mm, x = 0 plane
# ---------------------------------------------------------------------------
# A : lower control arm (LCA) inboard pivot axis  (chassis, fixed)
# B : upper control arm (UCA) inboard pivot axis  (chassis, fixed)
# C : lower ball joint  (LCA <-> upright)
# D : upper ball joint  (UCA <-> upright)        <- point of interest #2
# W : wheel center (on spin axis, in wheel mid-plane) <- point of interest #1
HARDPOINTS_YZ = {
    "A": (340.0, 190.0),
    "B": (450.0, 450.0),
    "C": (740.0, 160.0),
    "D": (695.0, 480.0),
    "W": (780.0, 330.0),
}

# ---------------------------------------------------------------------------
# 2. Wheel / tire (225/45 R18 on an 18 x 8 rim), all rigidly fixed to upright
# ---------------------------------------------------------------------------
TYRE_RADIUS = 330.0          # 18*25.4/2 + 0.45*225 = 329.9 -> 330 mm
TYRE_WIDTH = 225.0
TYRE_SHOULDER_FILLET = 45.0   # CAD shoulder radius; flat tread half-width = 112.5 - 45 = 67.5 mm
RIM_BEAD_RADIUS = 228.6      # 18 in / 2
RIM_FLANGE_RADIUS = 240.0
RIM_BARREL_OUTER_R = 215.0
RIM_BARREL_INNER_R = 205.0
RIM_WIDTH = 203.2            # 8 in
WHEEL_OFFSET_ET = 45.0       # hub face is 45 mm outboard of rim center plane
HUB_FACE_Y = HARDPOINTS_YZ["W"][0] + WHEEL_OFFSET_ET   # 825 mm
BRAKE_DISC_RADIUS = 160.0    # 320 mm rotor
BRAKE_DISC_THICK = 28.0

STATIC_CAMBER_DEG = 0.0      # wheel plane vertical at design position

# ---------------------------------------------------------------------------
# 3. Out-of-plane (x) layout used only by the 3D CAD / animation.
#    Pivot axes are parallel to x  ->  motion is exactly planar in y-z.
# ---------------------------------------------------------------------------
LCA_BUSHING_X = (170.0, -170.0)   # front / rear LCA bushings on the A axis
UCA_BUSHING_X = (150.0, -150.0)   # front / rear UCA bushings on the B axis

# Coil-over (spring + damper).  VISUAL ONLY: it is a force element, not a rigid
# link, so it does not enter the kinematic equations.  Its lower eye E is a
# point fixed on the LCA, its upper mount F is fixed to the chassis.
COILOVER_LCA_FRACTION = 0.75       # E = A + 0.75 (C - A) (+ small offset)
COILOVER_E_OFFSET_Z = 25.0          # eye sits 25 mm above the arm center-line
COILOVER_F_YZ = (480.0, 700.0)      # chassis shock-tower mount
SPRING_MEAN_RADIUS = 40.0
SPRING_WIRE_RADIUS = 6.0

# ---------------------------------------------------------------------------
# 4. Prescribed motion (kinematic input)
# ---------------------------------------------------------------------------
# Vertical wheel-center displacement relative to the chassis:
#     s(t) = S_AMP * sin(2*pi*F_HZ*t)
# s > 0 : compression (jounce / bump), s < 0 : rebound (droop)
S_AMP = 75.0        # mm  (typical passenger-car travel is roughly +/-75..100)
F_HZ = 1.0          # Hz  (one compression + rebound cycle per second)
T_END = 1.0         # s   (exactly one cycle)
N_STEPS = 401       # time samples for the analysis (dt = 2.5 ms)


# ---------------------------------------------------------------------------
# Derived quantities (computed, never typed twice)
# ---------------------------------------------------------------------------
def P(name: str) -> np.ndarray:
    """Hard point as a 2-vector (y, z) in mm."""
    return np.array(HARDPOINTS_YZ[name], dtype=float)


def P3(name: str, x: float = 0.0) -> np.ndarray:
    """Hard point as a 3-vector (x, y, z) in mm."""
    y, z = HARDPOINTS_YZ[name]
    return np.array([x, y, z], dtype=float)


A, B, C0, D0, W0 = P("A"), P("B"), P("C"), P("D"), P("W")

L1 = float(np.linalg.norm(B - A))     # ground link (chassis) A-B
L2 = float(np.linalg.norm(C0 - A))    # LCA  A-C
L3 = float(np.linalg.norm(D0 - C0))   # upright C-D (kingpin length)
L4 = float(np.linalg.norm(D0 - B))    # UCA  B-D
P_CW = float(np.linalg.norm(W0 - C0))  # C-W distance on the upright
P_DW = float(np.linalg.norm(W0 - D0))  # D-W distance on the upright


def _ang(v: np.ndarray) -> float:
    return math.atan2(v[1], v[0])


TH2_0 = _ang(C0 - A)        # LCA angle  (from +y, CCW about +x)
TH3_0 = _ang(D0 - C0)       # upright (C->D) angle
TH4_0 = _ang(D0 - B)        # UCA angle
BETA = _ang(W0 - C0) - TH3_0  # fixed angle of C->W relative to C->D in upright

COILOVER_E0 = A + COILOVER_LCA_FRACTION * (C0 - A) + np.array([0.0, COILOVER_E_OFFSET_Z])
COILOVER_F = np.array(COILOVER_F_YZ, dtype=float)


def design_summary() -> dict:
    """Static design numbers used in docs and checks."""
    kpi = math.degrees(math.atan2(-(D0 - C0)[0], (D0 - C0)[1]))   # kingpin inclination
    # kingpin axis intersection with ground (z = 0) and scrub radius
    t = -C0[1] / (D0 - C0)[1]
    y_kp_ground = C0[0] + t * (D0 - C0)[0]
    scrub = W0[0] - y_kp_ground
    # instant center of the upright = intersection of lines A-C and B-D
    ic = line_intersection(A, C0, B, D0)
    return {
        "hardpoints_mm": {k: list(v) for k, v in HARDPOINTS_YZ.items()},
        "link_lengths_mm": {"L1_AB_chassis": L1, "L2_AC_LCA": L2, "L3_CD_upright": L3,
                            "L4_BD_UCA": L4, "CW_on_upright": P_CW, "DW_on_upright": P_DW},
        "static_angles_deg": {"theta2_LCA": math.degrees(TH2_0), "theta3_upright_CD": math.degrees(TH3_0),
                              "theta4_UCA": math.degrees(TH4_0), "beta_CW_rel_CD": math.degrees(BETA)},
        "UCA_to_LCA_length_ratio": L4 / L2,
        "kingpin_inclination_deg": kpi,
        "scrub_radius_mm": scrub,
        "static_instant_centre_yz_mm": list(ic),
        "front_view_swing_arm_length_mm": float(np.linalg.norm(W0 - ic)),
        "tyre_radius_mm": TYRE_RADIUS,
        "track_width_mm": 2 * W0[0],
        "static_camber_deg": STATIC_CAMBER_DEG,
        "input": {"type": "s(t) = S_AMP sin(2 pi f t)", "S_AMP_mm": S_AMP, "f_Hz": F_HZ,
                  "T_end_s": T_END, "N_steps": N_STEPS},
    }


def line_intersection(p1, p2, p3, p4) -> np.ndarray:
    """Intersection of line p1-p2 with line p3-p4 (2D)."""
    d1, d2 = p2 - p1, p4 - p3
    den = d1[0] * d2[1] - d1[1] * d2[0]
    t = ((p3 - p1)[0] * d2[1] - (p3 - p1)[1] * d2[0]) / den
    return p1 + t * d1


def export_json(path: str | Path) -> None:
    data = design_summary()
    data["wheel"] = {"tyre_radius": TYRE_RADIUS, "tyre_width": TYRE_WIDTH, "rim_width": RIM_WIDTH,
                     "rim_bead_radius": RIM_BEAD_RADIUS, "rim_flange_radius": RIM_FLANGE_RADIUS,
                     "wheel_offset_ET": WHEEL_OFFSET_ET, "hub_face_y": HUB_FACE_Y,
                     "brake_disc_radius": BRAKE_DISC_RADIUS}
    data["out_of_plane_layout_mm"] = {"LCA_bushing_x": LCA_BUSHING_X, "UCA_bushing_x": UCA_BUSHING_X}
    data["coilover_visual_only"] = {"E0_yz": list(COILOVER_E0), "F_yz": list(COILOVER_F)}
    Path(path).write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    print(json.dumps(design_summary(), indent=2))
