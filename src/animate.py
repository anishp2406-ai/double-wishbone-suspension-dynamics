"""
animate.py -- 3D motion visualization of the suspension through compression and rebound.

The CAD meshes exported by cad/build_cad.py (design pose, global frame) are
moved every frame by the rigid-body transforms computed from the kinematic
solution, so the animation is the mathematical model, not a separate guess:

    LCA            : rotation  (th2 - th2_0)  about the fixed axis through A
    UCA            : rotation  (th4 - th4_0)  about the fixed axis through B
    upright group  : rotation  (th3 - th3_0)  about C, then translation C0 -> C(t)
                     (upright, hub + brake disc, rim, tire: one rigid body; no wheel spin)
    shaker pad     : vertical translation so its top touches the lowest tire point
    coil-over      : rebuilt every frame between E(t) (on the LCA) and F (chassis) -- visual only

Layout of each video frame (1920 x 1080):
    top-left  : perspective 3/4 rear view
    top-right : orthographic front view (y-z plane), tire translucent, kinematic skeleton,
                body frames {W} and {D}, paths of W and D
    bottom    : s(t), camber(t), |v| of W and D with a moving cursor

Run headless:  xvfb-run -a python src/animate.py            (full video + GIF)
               xvfb-run -a python src/animate.py --preview  (single frames for checking)
"""
from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pyvista as pv              # noqa: E402
from PIL import Image, ImageDraw, ImageFont   # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geometry as g              # noqa: E402
import kinematics as k            # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STL = ROOT / "cad" / "stl"
OUT = ROOT / "results" / "animation"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"

FRAMES_PER_CYCLE = 60
FPS = 30            # 60 frames / 30 fps = 2 s per 1 s cycle  -> 0.5x real time
VIEW_W, VIEW_H = 960, 676
HEADER_H = 44
STRIP_H = 360

# coil-over visual parameters (identical to cad/build_cad.py COIL dict)
COIL = {"body_len": 300.0, "body_r": 25.0, "shaft_len": 330.0, "shaft_r": 9.0,
        "perch_offset": 110.0, "top_seat_offset": 40.0, "n_coils": 7, "seat_r": 52.0}


# ---------------------------------------------------------------------------
# rigid-body transforms of every CAD body at one instant (also used by verify.py)
# ---------------------------------------------------------------------------
def body_transforms(sol: k.Solution, i: int) -> dict:
    th2, th3, th4 = sol.q[i]
    C = sol.pos["C"][i]
    phi = th3 - g.TH3_0
    contact_z = k.tyre_lowest_point(sol.pos["W"][i], phi)[1]
    T_pad = np.eye(4); T_pad[2, 3] = contact_z
    T_up = k.T_rigid_about(g.C0, C, phi)
    return {"ground": np.eye(4),
            "LCA": k.T_rigid_about(g.A, g.A, th2 - g.TH2_0),
            "UCA": k.T_rigid_about(g.B, g.B, th4 - g.TH4_0),
            "upright": T_up,
            "rig_pad": T_pad}


def coilover_meshes(E_yz, F_yz=g.COILOVER_F):
    E = np.array([0.0, *E_yz]); F = np.array([0.0, *F_yz])
    ax = (F - E) / np.linalg.norm(F - E)
    body = pv.Cylinder(center=E + ax * COIL["body_len"] / 2, direction=ax, radius=COIL["body_r"],
                       height=COIL["body_len"], resolution=40)
    shaft = pv.Cylinder(center=F - ax * COIL["shaft_len"] / 2, direction=ax, radius=COIL["shaft_r"],
                        height=COIL["shaft_len"], resolution=24)
    p0 = E + ax * COIL["perch_offset"]; p1 = F - ax * COIL["top_seat_offset"]
    perch = pv.Cylinder(center=p0 - ax * 3, direction=ax, radius=COIL["seat_r"], height=6, resolution=48)
    top = pv.Cylinder(center=p1 + ax * 3, direction=ax, radius=COIL["seat_r"], height=6, resolution=48)
    # helix between the seats
    u = np.cross(ax, [1.0, 0, 0]); u /= np.linalg.norm(u); w = np.cross(ax, u)
    n = 400
    tt = np.linspace(0, 1, n); ang = 2 * np.pi * COIL["n_coils"] * tt
    pts = (p0 + np.outer(tt, p1 - p0) + g.SPRING_MEAN_RADIUS * (np.outer(np.cos(ang), u) + np.outer(np.sin(ang), w)))
    spring = pv.Spline(pts, n).tube(radius=g.SPRING_WIRE_RADIUS, n_sides=14)
    damper = body.merge(shaft).merge(perch).merge(top)
    return damper.triangulate(), spring.triangulate()


def triad(origin, R, length=90.0):
    """Three arrows for a body frame (x red, y green, z blue)."""
    cols = ["#d62728", "#2ca02c", "#1f5fd6"]
    return [(pv.Arrow(start=origin, direction=R[:, j], scale=length, tip_length=0.22,
                      tip_radius=0.07, shaft_radius=0.025), cols[j]) for j in range(3)]


# ---------------------------------------------------------------------------
# bottom strip (matplotlib) with moving cursor
# ---------------------------------------------------------------------------
class Strip:
    def __init__(self, sol):
        self.sol = sol
        plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                             "axes.edgecolor": "#bbbbbb", "xtick.color": "#666666", "ytick.color": "#666666"})
        self.fig, self.axs = plt.subplots(1, 3, figsize=(19.2, 3.6), dpi=100)
        t = sol.t
        series = [(sol.s, "wheel travel s [mm]", [(sol.s, BLUE, None)]),
                  (sol.camber_deg, "camber γ [deg]", [(sol.camber_deg, BLUE, None)]),
                  (None, "speed |v| [m/s]", [(np.linalg.norm(sol.vel["W"], axis=1) / 1e3, BLUE, "W wheel center"),
                                            (np.linalg.norm(sol.vel["D"], axis=1) / 1e3, ORANGE, "D upper ball joint")])]
        self.cursors, self.dots = [], []
        for ax, (_, lab, lines) in zip(self.axs, series):
            ax.axvspan(0, 0.5 / g.F_HZ, color="#f3f3f3", lw=0)
            ax.grid(color="#e6e6e6"); ax.axhline(0, color="#aaaaaa", lw=0.8)
            dots = []
            for y, c, name in lines:
                ax.plot(t, y, color=c, lw=2, label=name)
                d, = ax.plot([], [], "o", color=c, ms=8, mec="white", mew=1.5); dots.append((d, y))
            ax.set_title(lab, loc="left", fontweight="bold", fontsize=12)
            ax.set_xlabel("time [s]  (shaded = compression half-cycle)")
            if lines[0][2]:
                ax.legend(frameon=False, fontsize=10, loc="lower right", bbox_to_anchor=(1.0, 0.98), ncol=2)
            self.cursors.append(ax.axvline(0, color="#191919", lw=1))
            self.dots.append(dots)
        self.fig.tight_layout()

    def render(self, i) -> Image.Image:
        t = self.sol.t[i]
        for cur, dots in zip(self.cursors, self.dots):
            cur.set_xdata([t, t])
            for d, y in dots:
                d.set_data([t], [y[i]])
        buf = io.BytesIO()
        self.fig.savefig(buf, format="png", facecolor="white")
        buf.seek(0)
        return Image.open(buf).convert("RGB").resize((2 * VIEW_W, STRIP_H))


# ---------------------------------------------------------------------------
# 3D scene
# ---------------------------------------------------------------------------
class Scene:
    def __init__(self, sol):
        self.sol = sol
        man = json.loads((ROOT / "cad" / "parts_manifest.json").read_text())["parts"]
        body_of = {"chassis": "ground", "rig_base": "ground", "lower_control_arm": "LCA",
                   "upper_control_arm": "UCA", "upright": "upright", "hub_brake_disc": "upright",
                   "wheel_rim": "upright", "tyre": "upright", "shaker_pad": "rig_pad"}
        self.p = pv.Plotter(off_screen=True, shape=(1, 2), window_size=(2 * VIEW_W, VIEW_H), border=False)
        self.p.set_background("white")
        self.actors = []   # (actor, body)
        for vp in (0, 1):
            self.p.subplot(0, vp)
            for name, body in body_of.items():
                mesh = pv.read(STL / f"{name}.stl")
                if name == "shaker_pad":       # STL is modeled with top at z = 0
                    pass
                opacity = 1.0
                if vp == 1 and name in ("tyre", "wheel_rim"):
                    opacity = 0.18 if name == "tyre" else 0.25
                if vp == 1 and name == "hub_brake_disc":
                    opacity = 0.35
                a = self.p.add_mesh(mesh, color=man[name]["color_rgb"], smooth_shading=True,
                                    split_sharp_edges=True, specular=0.35, specular_power=20, opacity=opacity)
                self.actors.append((a, body))
        # coil-over (rebuilt each frame): one shared mesh per piece for both viewports
        d, s = coilover_meshes(sol.pos["E"][0])
        self.damper, self.spring = d.copy(), s.copy()
        for vp in (0, 1):
            self.p.subplot(0, vp)
            self.p.add_mesh(self.damper, color=(0.55, 0.56, 0.58), smooth_shading=True, specular=0.5)
            self.p.add_mesh(self.spring, color=(0.90, 0.68, 0.10), smooth_shading=True, specular=0.4)
        # front-view extras: paths of W and D, skeleton, frames
        self.p.subplot(0, 1)
        W3 = np.c_[np.full(len(sol.t), 260.0), sol.pos["W"]]   # drawn in front of the tire (x = 260)
        D3 = np.c_[np.full(len(sol.t), 260.0), sol.pos["D"]]
        self.p.add_mesh(pv.Spline(W3, 300), color=BLUE, line_width=4)
        self.p.add_mesh(pv.Spline(D3, 300), color=ORANGE, line_width=4)
        self.skel = pv.PolyData()
        self.skel_actor = self.p.add_mesh(self._skeleton(0), color="#191919", line_width=3,
                                          render_lines_as_tubes=False)
        self.skel_pts = self.p.add_mesh(self._joints(0), color="#191919", point_size=14,
                                        render_points_as_spheres=True)
        self.poi = {n: self.p.add_mesh(pv.PolyData(np.zeros((1, 3))), color=c, point_size=22,
                                       render_points_as_spheres=True) for n, c in (("W", BLUE), ("D", ORANGE))}
        self.triads = []
        # cameras
        self.p.subplot(0, 0)
        self.p.camera_position = [(-2300, -900, 1400), (0, 600, 250), (0, 0, 1)]
        self.p.camera.view_angle = 27
        self.p.add_axes(line_width=3, labels_off=False)
        self.p.subplot(0, 1)
        self.p.camera_position = [(4000, 610, 320), (0, 610, 320), (0, 0, 1)]
        self.p.enable_parallel_projection()
        self.p.camera.parallel_scale = 465
        self.p.enable_anti_aliasing("ssaa")
        self.p.show(auto_close=False)

    def _pts(self, i):
        P = self.sol.pos
        return {n: np.array([270.0, *P[n][i]]) for n in ("A", "B", "C", "D", "W")}

    def _skeleton(self, i):
        q = self._pts(i)
        segs = [("A", "C"), ("B", "D"), ("C", "D"), ("C", "W"), ("D", "W")]
        pts = np.array([q[a] for s in segs for a in s])
        lines = np.hstack([[2, 2 * j, 2 * j + 1] for j in range(len(segs))])
        return pv.PolyData(pts, lines=lines)

    def _joints(self, i):
        q = self._pts(i)
        return pv.PolyData(np.array([q[n] for n in "ABC"]))

    def update(self, i):
        sol = self.sol
        T = body_transforms(sol, i)
        for a, body in self.actors:
            a.user_matrix = T[body]
        d, s = coilover_meshes(sol.pos["E"][i])
        self.damper.copy_from(d); self.spring.copy_from(s)
        self.p.subplot(0, 1)
        self.skel_actor.mapper.dataset.copy_from(self._skeleton(i))
        self.skel_pts.mapper.dataset.copy_from(self._joints(i))
        q = self._pts(i)
        for n in ("W", "D"):
            self.poi[n].mapper.dataset.points = q[n][None, :]
        for a in self.triads:
            self.p.remove_actor(a)
        self.triads = []
        R = k.rot_x(sol.phi_upright[i])
        for n in ("W", "D"):
            for mesh, c in triad(q[n] + np.array([15.0, 0, 0]), R):
                self.triads.append(self.p.add_mesh(mesh, color=c))
        self.p.render()
        return Image.fromarray(self.p.screenshot(return_img=True))


def compose(top: Image.Image, strip: Image.Image, sol: k.Solution, i: int) -> Image.Image:
    W_ = 2 * VIEW_W
    frame = Image.new("RGB", (W_, HEADER_H + VIEW_H + STRIP_H), "white")
    frame.paste(top.resize((W_, VIEW_H)), (0, HEADER_H))
    frame.paste(strip, (0, HEADER_H + VIEW_H))
    dr = ImageDraw.Draw(frame)
    try:
        f_b = ImageFont.truetype("DejaVuSans-Bold.ttf", 20)
        f = ImageFont.truetype("DejaVuSans.ttf", 17)
        f_s = ImageFont.truetype("DejaVuSans.ttf", 15)
    except OSError:
        f_b = f = f_s = ImageFont.load_default()
    dr.text((14, 11), "Double-wishbone suspension: compression & rebound", fill=(25, 25, 25), font=f_b)
    nz = lambda v: 0.0 if abs(v) < 5e-4 else v      # avoid printing -0.000
    status = (f"t = {sol.t[i]:5.3f} s    s = {sol.s[i]:+6.1f} mm    camber = {nz(sol.camber_deg[i]):+5.2f}°    "
              f"ω3 = {nz(sol.qd[i, 1]):+.3f} rad/s    |vW| = {np.linalg.norm(sol.vel['W'][i]) / 1e3:.3f} m/s    "
              f"|vD| = {np.linalg.norm(sol.vel['D'][i]) / 1e3:.3f} m/s")
    dr.text((W_ - 14, 13), status, fill=(25, 25, 25), font=f, anchor="ra")
    dr.line([(0, HEADER_H - 1), (W_, HEADER_H - 1)], fill=(220, 220, 220), width=2)
    dr.line([(VIEW_W, HEADER_H), (VIEW_W, HEADER_H + VIEW_H)], fill=(220, 220, 220), width=2)
    y0 = HEADER_H + 8
    for x0 in (0, VIEW_W + 2):
        dr.rectangle([x0, HEADER_H, x0 + VIEW_W - 2, HEADER_H + 34], fill="white")
    dr.text((14, y0), "3/4 rear-inboard view: CAD meshes moved by the kinematic solution", fill=(60, 60, 60), font=f)
    dr.text((VIEW_W + 14, y0), "Front view (y-z plane, orthographic), tire translucent", fill=(60, 60, 60), font=f)
    legend = ["frames {W}, {D} fixed to upright: x red, y green, z blue",
              "blue path = W (wheel center)   orange path = D (upper ball joint)",
              "black = kinematic skeleton A-C, B-D, C-D-W"]
    for j, line in enumerate(legend):
        dr.text((VIEW_W + 14, HEADER_H + VIEW_H - 76 + 22 * j), line, fill=(60, 60, 60), font=f_s)
    dr.text((14, y0 + 24), f"playback {FRAMES_PER_CYCLE / FPS / g.T_END:.0f}x slower than real time  "
            f"(input: 1 Hz, ±{g.S_AMP:.0f} mm wheel travel)", fill=(100, 100, 100), font=f_s)
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0.0, g.T_END, FRAMES_PER_CYCLE + 1)[:-1]     # periodic: last frame != first
    sol = k.solve(t)
    scene, strip = Scene(sol), Strip(sol)
    if args.preview:
        for i in (0, 15, 45):
            compose(scene.update(i), strip.render(i), sol, i).save(OUT / f"preview_frame_{i:02d}.png")
        print("previews written"); return
    frames_dir = OUT / "frames"; frames_dir.mkdir(exist_ok=True)
    for f in frames_dir.glob("*.png"):
        f.unlink()
    frames = []
    for i in range(len(t)):
        fr = compose(scene.update(i), strip.render(i), sol, i)
        fr.save(frames_dir / f"frame_{i:03d}.png")
        frames.append(fr)
        print(f"\rframe {i + 1}/{len(t)}", end="", flush=True)
    print()
    # key frames kept as stills for the report
    for i, name in ((0, "design"), (15, "full_bump"), (45, "full_rebound")):
        frames[i].save(OUT / f"still_{name}.png")
    # MP4: two cycles, H.264
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-stream_loop", "1", "-framerate", str(FPS),
                    "-i", str(frames_dir / "frame_%03d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "18", str(OUT / "suspension_motion.mp4")], check=True)
    # GIF: one looping cycle at half resolution (palette-optimized)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i",
                    str(frames_dir / "frame_%03d.png"), "-vf",
                    "scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=192[p];[b][p]paletteuse=dither=bayer",
                    "-loop", "0", str(OUT / "suspension_motion.gif")], check=True)
    for f in frames_dir.glob("*.png"):
        f.unlink()
    frames_dir.rmdir()
    print("wrote", OUT / "suspension_motion.mp4", "and .gif")


if __name__ == "__main__":
    main()
