"""
run_all.py -- regenerate every deliverable from scratch, in dependency order.

    python run_all.py              # everything (renders need a display; see below)
    python run_all.py --no-render  # skip the OpenGL renders + animation

On a headless Linux machine run it as:  xvfb-run -a python run_all.py
"""
import subprocess
import sys

STEPS = [
    ("CAD model -> STEP/STL", ["cad/build_cad.py"], False),
    ("dimensioned drawing", ["cad/make_drawing.py"], False),
    ("simulation -> CSV/JSON", ["src/simulate.py"], False),
    ("plots", ["src/plots.py"], False),
    ("verification", ["src/verify.py"], False),
    ("CAD renders", ["cad/render_cad.py"], True),
    ("3D animation", ["src/animate.py"], True),
]

if __name__ == "__main__":
    skip_render = "--no-render" in sys.argv
    for name, args, needs_gl in STEPS:
        if needs_gl and skip_render:
            print(f"--- skipping {name}"); continue
        print(f"=== {name}")
        subprocess.run([sys.executable, *args], check=True)
    subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/"], check=True)
    print("All steps completed.")
