"""
render_cad.py -- static renders of the CAD assembly (iso / front / top / exploded-free detail).
Uses the STL meshes exported by build_cad.py.  Needs an OpenGL context:
on a headless Linux machine run it through  xvfb-run -a python cad/render_cad.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pyvista as pv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import geometry as g  # noqa: E402

STL = ROOT / "cad" / "stl"
OUT = ROOT / "cad" / "renders"


def load_parts(skip=()):
    man = json.loads((ROOT / "cad" / "parts_manifest.json").read_text())
    return {n: (pv.read(STL / f"{n}.stl"), info["color_rgb"]) for n, info in man["parts"].items() if n not in skip}


def add_parts(p, parts, opacity=None):
    for name, (mesh, rgb) in parts.items():
        op = (opacity or {}).get(name, 1.0)
        p.add_mesh(mesh, color=rgb, smooth_shading=True, split_sharp_edges=True,
                   specular=0.35, specular_power=20, opacity=op)


def hardpoint_labels(p):
    pts = [g.P3(n) for n in "ABCDW"]
    p.add_point_labels(pts, [f"{n} ({g.HARDPOINTS_YZ[n][0]:.0f}, {g.HARDPOINTS_YZ[n][1]:.0f})" for n in "ABCDW"],
                       point_size=14, point_color="red", font_size=18, shape_opacity=0.75,
                       always_visible=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    parts = load_parts()
    views = {
        "iso_front_left": dict(position=(2600, 2400, 1300), focal=(0, 560, 250), up=(0, 0, 1)),
        "front_view":     dict(position=(4000, 560, 250), focal=(0, 560, 250), up=(0, 0, 1), ortho=True),
        "rear_iso_inboard": dict(position=(-2300, -900, 1400), focal=(0, 580, 300), up=(0, 0, 1)),
        "front_iso_inboard": dict(position=(2300, -700, 1500), focal=(0, 580, 320), up=(0, 0, 1)),
        "top_view":       dict(position=(0, 560, 4000), focal=(0, 560, 250), up=(1, 0, 0), ortho=True),
    }
    for name, v in views.items():
        for labelled in (False, True):
            p = pv.Plotter(off_screen=True, window_size=(1600, 1200))
            p.set_background("white")
            op = {"tyre": 0.35, "wheel_rim": 0.6} if labelled else None
            add_parts(p, parts, op)
            if labelled:
                hardpoint_labels(p)
            p.camera_position = [v["position"], v["focal"], v["up"]]
            if v.get("ortho"):
                p.enable_parallel_projection()
                p.camera.parallel_scale = 620
            else:
                p.camera.view_angle = 28
            p.enable_anti_aliasing("ssaa")
            fn = OUT / f"{name}{'_hardpoints' if labelled else ''}.png"
            p.screenshot(str(fn))
            p.close()
            print("wrote", fn)


if __name__ == "__main__":
    main()
