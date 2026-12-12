"""
build_cad.py -- parametric CAD model of the double-wishbone corner (CadQuery).

Every dimension comes from src/geometry.py.  All parts are modeled in the
global/chassis frame {G} at the static design position, so the hard points in
the STEP files are exactly the hard points used by the kinematic solver.

Outputs
  cad/step/<part>.step                 individual parts (open in Fusion 360 / SolidWorks / FreeCAD)
  cad/step/suspension_assembly.step    colored assembly
  cad/stl/<part>.stl                   meshes (used by the animation)
  cad/parts_manifest.json              part list, body each part belongs to, colors

Run:  python cad/build_cad.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cadquery as cq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import geometry as g  # noqa: E402

V = cq.Vector


# ---------------------------------------------------------------------------
# primitive helpers (all coordinates are global (x, y, z) in mm)
# ---------------------------------------------------------------------------
def cyl(p1, p2, r) -> cq.Solid:
    p1, p2 = V(*p1), V(*p2)
    d = p2 - p1
    return cq.Solid.makeCylinder(r, d.Length, p1, d.normalized())


def tube(p1, p2, r_out, r_in) -> cq.Shape:
    return cyl(p1, p2, r_out).cut(cyl(p1, p2, r_in))


def sphere(c, r) -> cq.Solid:
    return cq.Solid.makeSphere(r, V(*c), angleDegrees1=-90, angleDegrees2=90)


def box(xmin, xmax, ymin, ymax, zmin, zmax) -> cq.Solid:
    return cq.Solid.makeBox(xmax - xmin, ymax - ymin, zmax - zmin, V(xmin, ymin, zmin))


def fuse(*shapes) -> cq.Shape:
    out = shapes[0]
    for s in shapes[1:]:
        out = out.fuse(s)
    return out.clean()


def to_wheel_axis(shape: cq.Shape) -> cq.Shape:
    """Parts of the wheel group are built about the local z axis at the origin;
    rotate local +z onto global +y (outboard) and move to the wheel center W."""
    return shape.rotate(V(0, 0, 0), V(1, 0, 0), -90).translate(V(0, g.W0[0], g.W0[1]))


A3 = lambda x=0.0: g.P3("A", x)
B3 = lambda x=0.0: g.P3("B", x)
C3, D3, W3 = g.P3("C"), g.P3("D"), g.P3("W")
yA, zA = g.A; yB, zB = g.B; yC, zC = g.C0; yD, zD = g.D0; yW, zW = g.W0
E0 = (0.0, *g.COILOVER_E0)
F0 = (0.0, *g.COILOVER_F)

# ball-joint dimensions
BALL_R_LOWER, BALL_R_UPPER = 16.0, 15.0


# ---------------------------------------------------------------------------
# 1. chassis (fixed): subframe, apron/tower, clevis brackets, pivot pins, shock mount
# ---------------------------------------------------------------------------
def make_chassis() -> cq.Shape:
    """Open ladder-type tower so the mechanism stays visible: lower cross-member,
    two vertical posts, an upper-arm rail and a top rail carrying the shock mount."""
    parts = [box(-230, 230, 140, 300, 150, 235),          # lower subframe cross-member
             box(-230, 230, 300, 380, 150, 235),          # cross-member web towards the LCA clevises
             box(-230, -190, 380, 420, 150, 760),         # rear post
             box(190, 230, 380, 420, 150, 760),           # front post
             box(-230, 230, 380, 420, zB - 25, zB + 25),  # upper-arm rail (carries the UCA clevises)
             box(-230, 230, 380, 420, 715, 760)]          # top rail
    # LCA clevis ears + pins (bushing sleeve occupies x_b +/- 30)
    for xb in g.LCA_BUSHING_X:
        for side in (-1, 1):
            xe = xb + side * 36
            parts.append(box(xe - 5, xe + 5, 290, yA + 32, zA - 32, zA + 32))
        parts.append(cyl((xb - 42, yA, zA), (xb + 42, yA, zA), 8))
    # UCA clevis ears + pins (bushing sleeve occupies x_b +/- 25)
    for xb in g.UCA_BUSHING_X:
        for side in (-1, 1):
            xe = xb + side * 31
            parts.append(box(xe - 5, xe + 5, 415, yB + 28, zB - 28, zB + 28))
        parts.append(cyl((xb - 37, yB, zB), (xb + 37, yB, zB), 7))
    # shock-tower top plate and upper eye clevis at F
    yF, zF = g.COILOVER_F
    parts.append(box(-90, 90, 410, 570, 725, 750))
    for side in (-1, 1):
        parts.append(box(side * 20 - 4, side * 20 + 4, yF - 22, yF + 22, zF - 18, 725))
    parts.append(cyl((-28, yF, zF), (28, yF, zF), 6))
    return fuse(*parts)


# ---------------------------------------------------------------------------
# 2. lower control arm (rotates about axis through A parallel to x)
# ---------------------------------------------------------------------------
def make_lca() -> cq.Shape:
    parts = []
    for xb in g.LCA_BUSHING_X:
        parts.append(tube((xb - 30, yA, zA), (xb + 30, yA, zA), 25, 8.5))     # bushing sleeve
        parts.append(cyl((xb, yA, zA), (0, yC, zC), 14))                       # leg
    # ball-joint socket housing at C (ball itself belongs to the upright)
    housing = cyl((0, yC, zC - 20), (0, yC, zC + 8), 27).cut(sphere(C3, BALL_R_LOWER + 0.5))
    parts.append(housing)
    # coil-over lower mount: gusset plate between legs, two ears, cross pin at E
    yE, zE = g.COILOVER_E0
    parts.append(box(-44, 44, yE - 28, yE + 28, zE - 33, zE - 21))
    for side in (-1, 1):
        parts.append(box(side * 20 - 4, side * 20 + 4, yE - 16, yE + 16, zE - 24, zE + 12))
    parts.append(cyl((-28, yE, zE), (28, yE, zE), 6))
    # remove the bore of the bushing sleeves again (legs filled them)
    shape = fuse(*parts)
    for xb in g.LCA_BUSHING_X:
        shape = shape.cut(cyl((xb - 31, yA, zA), (xb + 31, yA, zA), 8.5))
    return shape


# ---------------------------------------------------------------------------
# 3. upper control arm (rotates about axis through B parallel to x)
# ---------------------------------------------------------------------------
def make_uca() -> cq.Shape:
    parts = []
    for xb in g.UCA_BUSHING_X:
        parts.append(tube((xb - 25, yB, zB), (xb + 25, yB, zB), 22, 7.5))
        parts.append(cyl((xb, yB, zB), (0, yD, zD), 12))
    housing = cyl((0, yD, zD - 8), (0, yD, zD + 20), 25).cut(sphere(D3, BALL_R_UPPER + 0.5))
    parts.append(housing)
    shape = fuse(*parts)
    for xb in g.UCA_BUSHING_X:
        shape = shape.cut(cyl((xb - 26, yB, zB), (xb + 26, yB, zB), 7.5))
    return shape


# ---------------------------------------------------------------------------
# 4. upright / knuckle (rigid body #3, carries both points of interest)
# ---------------------------------------------------------------------------
UPRIGHT_PROFILE_YZ = [(722, 190), (758, 190), (770, 280), (771, 385), (713, 448),
                      (677, 448), (697, 380), (705, 280)]


def make_upright() -> cq.Shape:
    # forged web: profile in the y-z plane extruded 40 mm in x (x = -20 .. +20)
    web = (cq.Workplane("YZ", origin=(-20, 0, 0))
           .polyline(UPRIGHT_PROFILE_YZ).close().extrude(40).val())
    boss = cyl((0, 712, zW), (0, 772, zW), 58)                      # wheel-bearing boss
    lower_eye = cyl((0, yC, 182), (0, yC, 200), 22)
    upper_eye = cyl((0, yD, 440), (0, yD, 452), 20)
    lower_stud = cyl((0, yC, zC), (0, yC, 190), 9)
    upper_stud = cyl((0, yD, 448), (0, yD, zD), 8)
    ball_c = sphere(C3, BALL_R_LOWER)
    ball_d = sphere(D3, BALL_R_UPPER)
    shape = fuse(web, boss, lower_eye, upper_eye, lower_stud, upper_stud, ball_c, ball_d)
    shape = shape.cut(cyl((0, 705, zW), (0, 780, zW), 30))         # bearing bore
    return shape


# ---------------------------------------------------------------------------
# 5. hub + brake disc (rigid with upright; wheel spin not modeled)
# ---------------------------------------------------------------------------
def make_hub_rotor() -> cq.Shape:
    hub_face = g.HUB_FACE_Y
    loc = lambda yy: yy - yW        # local axial coordinate (local z = global y - yW)
    parts = [cq.Solid.makeCylinder(29.5, loc(hub_face) - loc(700), V(0, 0, loc(700))),   # spindle
             cq.Solid.makeCylinder(70, loc(813) - loc(772), V(0, 0, loc(772))),          # hub flange
             cq.Solid.makeCylinder(105, loc(hub_face) - loc(813), V(0, 0, loc(813))),    # disc hat
             cq.Solid.makeCylinder(g.BRAKE_DISC_RADIUS, g.BRAKE_DISC_THICK, V(0, 0, loc(785)))
             .cut(cq.Solid.makeCylinder(100, g.BRAKE_DISC_THICK, V(0, 0, loc(785))))]   # friction ring
    for k in range(5):                                                                   # wheel studs, PCD 114.3
        a = 2 * math.pi * k / 5
        parts.append(cq.Solid.makeCylinder(6, 32, V(57.15 * math.cos(a), 57.15 * math.sin(a), loc(hub_face))))
    return to_wheel_axis(fuse(*parts))


# ---------------------------------------------------------------------------
# 6. rim 18 x 8 ET45 and 7. tire 225/45 R18
# ---------------------------------------------------------------------------
def make_rim() -> cq.Shape:
    h = g.RIM_WIDTH / 2
    barrel = cq.Solid.makeCylinder(g.RIM_BARREL_OUTER_R, 2 * h, V(0, 0, -h)).cut(
        cq.Solid.makeCylinder(g.RIM_BARREL_INNER_R, 2 * h, V(0, 0, -h)))
    flanges = [cq.Solid.makeCylinder(g.RIM_FLANGE_RADIUS, 12, V(0, 0, z0)).cut(
               cq.Solid.makeCylinder(g.RIM_BARREL_INNER_R, 12, V(0, 0, z0))) for z0 in (-h, h - 12)]
    disc = cq.Solid.makeCylinder(g.RIM_BARREL_INNER_R + 1, 18, V(0, 0, g.WHEEL_OFFSET_ET))
    rim = fuse(barrel, *flanges, disc)
    rim = rim.cut(cq.Solid.makeCylinder(36, 40, V(0, 0, g.WHEEL_OFFSET_ET - 5)))       # center bore
    for k in range(5):
        a = 2 * math.pi * (k + 0.5) / 5
        rim = rim.cut(cq.Solid.makeCylinder(52, 40, V(138 * math.cos(a), 138 * math.sin(a), g.WHEEL_OFFSET_ET - 5)))
        a2 = 2 * math.pi * k / 5
        rim = rim.cut(cq.Solid.makeCylinder(7, 40, V(57.15 * math.cos(a2), 57.15 * math.sin(a2), g.WHEEL_OFFSET_ET - 5)))
    return to_wheel_axis(rim)


def make_tyre() -> cq.Shape:
    h = g.TYRE_WIDTH / 2
    ring = cq.Workplane("XY").workplane(offset=-h).circle(g.TYRE_RADIUS).circle(g.RIM_BEAD_RADIUS).extrude(2 * h)
    ring = ring.edges(cq.selectors.RadiusNthSelector(1)).fillet(g.TYRE_SHOULDER_FILLET)     # round the outer shoulders
    tyre = ring.val()
    for zc in (-55, 0, 55):                                             # circumferential tread grooves
        tyre = tyre.cut(cq.Solid.makeCylinder(g.TYRE_RADIUS + 1, 10, V(0, 0, zc - 5)).cut(
            cq.Solid.makeCylinder(g.TYRE_RADIUS - 8, 10, V(0, 0, zc - 5))))
    return to_wheel_axis(tyre)


# ---------------------------------------------------------------------------
# 8. coil-over at static length (VISUAL ONLY, re-generated each animation frame)
# ---------------------------------------------------------------------------
COIL = {"body_len": 300.0, "body_r": 25.0, "shaft_len": 330.0, "shaft_r": 9.0,
        "perch_offset": 110.0, "top_seat_offset": 40.0, "n_coils": 7, "seat_r": 52.0}


def make_coilover() -> cq.Shape:
    E, F = V(*E0), V(*F0)
    ax = (F - E).normalized()
    L = (F - E).Length
    body = cyl(E, E + ax * COIL["body_len"], COIL["body_r"])
    shaft = cyl(F - ax * COIL["shaft_len"], F, COIL["shaft_r"])
    eye_e = cyl((-14, *g.COILOVER_E0), (14, *g.COILOVER_E0), 15)
    eye_f = cyl((-14, *g.COILOVER_F), (14, *g.COILOVER_F), 14)
    p0 = E + ax * COIL["perch_offset"]
    p1 = F - ax * COIL["top_seat_offset"]
    perch = cyl(p0 - ax * 6, p0, COIL["seat_r"])
    top_seat = cyl(p1, p1 + ax * 6, COIL["seat_r"])
    spring_len = (p1 - p0).Length
    helix = cq.Wire.makeHelix(pitch=spring_len / COIL["n_coils"], height=spring_len, radius=g.SPRING_MEAN_RADIUS)
    profile = cq.Wire.makeCircle(g.SPRING_WIRE_RADIUS, V(g.SPRING_MEAN_RADIUS, 0, 0), V(0, 1, 0))
    spring = cq.Solid.sweep(profile, [], helix, isFrenet=True)
    # orient spring: local z -> axis, base at p0
    rot_axis = V(0, 0, 1).cross(ax)
    ang = math.degrees(math.acos(max(-1, min(1, V(0, 0, 1).dot(ax)))))
    spring = spring.rotate(V(0, 0, 0), rot_axis, ang).translate(p0)
    return fuse(body, shaft, eye_e, eye_f, perch, top_seat).fuse(spring)


# ---------------------------------------------------------------------------
# 9. test rig: shaker pad + actuator (pad moves with the prescribed input)
# ---------------------------------------------------------------------------
def make_shaker_pad() -> cq.Shape:
    return fuse(box(-170, 170, yW - 110, yW + 110, -40, 0), cyl((0, yW, -40), (0, yW, -330), 28))


def make_rig_base() -> cq.Shape:
    return fuse(cyl((0, yW, -250), (0, yW, -560), 48), box(-260, 260, yW - 260, yW + 260, -590, -560))


PARTS = {
    # name           : (builder,         body it is rigidly attached to,  color RGB 0..1)
    "chassis":        (make_chassis,    "ground",  (0.42, 0.44, 0.47)),
    "lower_control_arm": (make_lca,     "LCA",     (0.16, 0.36, 0.62)),
    "upper_control_arm": (make_uca,     "UCA",     (0.16, 0.36, 0.62)),
    "upright":        (make_upright,    "upright", (0.78, 0.79, 0.81)),
    "hub_brake_disc": (make_hub_rotor,  "upright", (0.55, 0.56, 0.58)),
    "wheel_rim":      (make_rim,        "upright", (0.24, 0.25, 0.27)),
    "tyre":           (make_tyre,       "upright", (0.09, 0.09, 0.10)),
    "coilover_static": (make_coilover,  "visual_only (regenerated per frame)", (0.90, 0.68, 0.10)),
    "shaker_pad":     (make_shaker_pad, "rig_pad (moves with input)", (0.33, 0.47, 0.42)),
    "rig_base":       (make_rig_base,   "ground",  (0.33, 0.35, 0.37)),
}


def main():
    step_dir, stl_dir = ROOT / "cad" / "step", ROOT / "cad" / "stl"
    step_dir.mkdir(parents=True, exist_ok=True); stl_dir.mkdir(parents=True, exist_ok=True)
    assy = cq.Assembly(name="double_wishbone_left_front")
    manifest = {"units": "mm", "frame": "global/chassis frame {G}, ISO 8855 (x fwd, y left=outboard, z up)",
                "pose": "static design position (s = 0)", "parts": {}}
    for name, (builder, body, rgb) in PARTS.items():
        shape = builder()
        cq.exporters.export(cq.Workplane().add(shape), str(step_dir / f"{name}.step"))
        cq.exporters.export(cq.Workplane().add(shape), str(stl_dir / f"{name}.stl"),
                            tolerance=0.25, angularTolerance=0.15)
        assy.add(shape, name=name, color=cq.Color(*rgb))
        bb = shape.BoundingBox()
        manifest["parts"][name] = {"body": body, "color_rgb": rgb, "volume_mm3": round(shape.Volume(), 1),
                                   "bbox_mm": [round(v, 2) for v in (bb.xmin, bb.xmax, bb.ymin, bb.ymax, bb.zmin, bb.zmax)]}
        print(f"  {name:20s} volume {shape.Volume()/1e3:9.1f} cm^3   valid={shape.isValid()}")
    assy.save(str(step_dir / "suspension_assembly.step"))
    (ROOT / "cad" / "parts_manifest.json").write_text(json.dumps(manifest, indent=2))
    g.export_json(ROOT / "cad" / "design_geometry.json")
    print("CAD export complete ->", step_dir)


if __name__ == "__main__":
    main()
