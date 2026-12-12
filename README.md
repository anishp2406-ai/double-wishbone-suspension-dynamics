<h1 align="center">Double-Wishbone Suspension Dynamics</h1>

<p align="center">
Anish Patel<br>
ME-UY 2223 Dynamics<br>
NYU Tandon School of Engineering<br>
December 11, 2026
</p>

<br>

## 1. Introduction

I selected this project based on my interest in automotive engineering and wanted to explore how suspension geometry affects wheel motion and alignment using concepts covered in Dynamics.

My objective was to study the relationship between the control arms, wheel upright, and wheel center during suspension compression and rebound. The project incorporates CAD modeling, rigid-body kinematic analysis, and motion simulation to visualize these relationships. The analysis focuses on the motion of two points on the upright during suspension travel. By comparing their motion, the project shows how the suspension geometry influences the wheel’s alignment.

<p align="center">
  <img src="cad/renders/rear_iso_inboard.png" width="520" alt="CAD assembly of the double-wishbone suspension on a fixed-chassis test rig">
</p>
<p align="center"><em>Figure 1. CAD assembly of the double-wishbone suspension on a fixed-chassis test rig.</em></p>

## 2. CAD Design

The model represents the left-front suspension of a passenger car. It consists of a fixed chassis, upper and lower control arms, a rigid upright, hub, and wheel. The front-view mechanism behaves as a four-bar linkage with one degree of freedom. The shorter upper control arm causes the upright to change orientation as the wheel travels.

The suspension assembly was modeled using CAD software and imported into SolidWorks for me to visually inspect and review its geometry. Here, I made changes and important design choices to improve the realism of the suspension and overall functionality of the assembly.

<p align="center">
  <img src="cad/renders/solidworks_import.png" width="620" alt="STEP assembly imported into SolidWorks">
</p>
<p align="center"><em>CAD assembly imported into SolidWorks.</em></p>

<p align="center">
  <img src="cad/drawings/front_view_dimensioned.png" width="860" alt="Dimensioned front view of the suspension at its design position">
</p>
<p align="center"><em>Figure 2. Dimensioned front view of the suspension at its design position.</em></p>

<p align="center"><em>Table 1. Suspension link dimensions.</em></p>

| Link | Endpoints | Length (mm) |
|:--|:--:|--:|
| Fixed chassis | A–B | 282.31 |
| Lower control arm | A–C | 401.12 |
| Upright | C–D | 323.15 |
| Upper control arm | B–D | 246.83 |

## 3. Reference Frames and Points of Interest

The fixed reference frame G is attached to the chassis, with x pointing forward, y toward the left side of the vehicle, and z upward. The suspension moves in the y–z plane and rotates about the x-axis, with positive rotation from y toward z.

The two points of interest are the wheel center (W), which represents wheel travel and lateral movement, and the upper ball joint (D), which helps show the rotation of the upright. Point D also provides a way to compare the motion of the upright with that of the upper control arm.

The reference frames at W and D are aligned with G at the starting position and rotate with the upright. The lower ball joint C is used as the reference point for the relative-motion calculations.

<p align="center">
  <img src="results/plots/fig08_front_view_linkage_and_paths.png" width="560" alt="Linkage configurations and the paths of W and D during suspension travel">
</p>
<p align="center"><em>Figure 3. Linkage configurations and the paths of W and D during suspension travel.</em></p>

## 4. Kinematic Analysis

The wheel center follows a sinusoidal displacement with an amplitude of 75 mm and a frequency of 1 Hz along the vertical axis. Positive displacement represents compression, while, on the other hand, negative displacement represents rebound. Using Ω = 2πf and amplitude S, the input motion can be defined by:

```math
\begin{aligned}
s(t) &= S\sin(\Omega t) \\
\frac{ds}{dt} &= S\Omega\cos(\Omega t) \\
\frac{d^2s}{dt^2} &= -S\Omega^2\sin(\Omega t)
\end{aligned}
```

Let L₂, L₃ and L₄ represent the lengths of AC, CD and BD. Let the corresponding link angles θ₂, θ₃ and θ₄ be measured from the positive y-axis. Let’s define e(θ) = (cos θ, sin θ), p = |CW|, and β as the fixed angle from CD to CW.

The vector loop must close, and the vertical position of the wheel center must follow the specified displacement:

```math
\begin{aligned}
L_2\, e(\theta_2) + L_3\, e(\theta_3) - L_4\, e(\theta_4) &= r(B) - r(A) \\
z(A) + L_2 \sin\theta_2 + p \sin(\theta_3 + \beta) &= z(W, 0) + s(t)
\end{aligned}
```

Our link angles are determined using Newton–Raphson, and the positions follow from the linkage geometry: r(C) = r(A) + L₂ e(θ₂), r(D) = r(C) + L₃ e(θ₃), and r(W) = r(C) + p e(θ₃ + β). Differentiating the constraint equations allows us to determine the angular velocities and accelerations of the suspension links. J represents the Jacobian matrix.

```math
\begin{aligned}
J\,\frac{dq}{dt} &= \left(0,\; 0,\; \frac{ds}{dt}\right)^{T} \\
J\,\frac{d^2q}{dt^2} &= \left(0,\; 0,\; \frac{d^2s}{dt^2}\right)^{T} - \frac{dJ}{dt}\,\frac{dq}{dt}
\end{aligned}
```

The vector q contains θ₂, θ₃ and θ₄. For either point P = W or D, the rigid-body relative-motion equations can give its velocity and acceleration using the motion of the lower ball joint C:

```math
\begin{aligned}
v(P) &= v(C) + \omega_3 \times r(P/C) \\
a(P) &= a(C) + \alpha_3 \times r(P/C) - \omega_3^{2}\, r(P/C)
\end{aligned}
```

The angular velocity and angular acceleration are directed along the x-axis. The acceleration equation accounts for both tangential and centripetal acceleration. Camber γ is defined as the negative of the upright rotation from its starting position, so an inward wheel tilt corresponds to negative camber.

```math
\varphi = \theta_3 - \theta_{3,0} \qquad \gamma = -\varphi
```

## 5. Simulation and Results

The simulation represents one cycle of suspension compression and rebound. The numerical analysis uses 401 time points, while the animation uses 60 frames calculated from the same equations. The control arms rotate about their chassis pivots, while the wheel and upright translate and rotate together.

<p align="center">
  <img src="results/animation/suspension_motion.gif" width="880" alt="Suspension motion simulation through compression and rebound">
</p>
<p align="center"><em>Suspension motion simulation (playback slowed to half speed). <a href="results/animation/suspension_motion.mp4">Full-resolution MP4</a></em></p>

<p align="center">
  <img src="results/plots/fig02_position.png" width="860" alt="Lateral and vertical displacement of W and D">
</p>
<p align="center"><em>Figure 4. Lateral and vertical displacement of W and D.</em></p>

<p align="center">
  <img src="results/plots/fig03_velocity.png" width="860" alt="Lateral and vertical velocity of W and D">
</p>
<p align="center"><em>Figure 5. Lateral and vertical velocity of W and D.</em></p>

The graphs show that both points move vertically and horizontally during suspension travel. The differences in their displacement and velocity illustrate the rotation of the upright.

## 6. Results and Discussion

<p align="center">
  <img src="results/plots/fig04_acceleration.png" width="860" alt="Lateral and vertical acceleration of W and D">
</p>
<p align="center"><em>Figure 6. Lateral and vertical acceleration of W and D.</em></p>

<p align="center">
  <img src="results/plots/fig07_camber_and_lateral_vs_travel.png" width="880" alt="Camber and lateral displacement as functions of wheel travel">
</p>
<p align="center"><em>Figure 7. Camber and lateral displacement as functions of wheel travel.</em></p>

The wheel center moves inward during compression while its camber becomes more negative. During rebound, the wheel tilts in the opposite direction. When compression and rebound are at their maximum, the wheel stops for a moment before reversing direction, even though its acceleration is not zero. At these points, the centripetal acceleration is zero because the angular velocities are zero. The results below show how wheel position and alignment change throughout the suspension motion.

<p align="center"><em>Table 2. Summary of the main simulation results (rounded for discussion).</em></p>

| Quantity | Result |
|:--|--:|
| Wheel travel | −75 to +75 mm |
| Camber at full compression | −3.26° |
| Camber at full rebound | +1.91° |
| Camber gain at design position | −0.85° per 25 mm |
| Wheel center lateral change at full compression | −10.91 mm |
| Maximum wheel center speed | 471.42 mm/s |
| Maximum upright angular speed | 0.311 rad/s |

## 7. Verification and Limitations

The results were checked for consistency with the linkage geometry, rigid-body motion equations, and CAD assembly. All 27 verification checks and 10 automated tests passed, and an independent calculation reproduced the worked example.

At t = 0.125 s, the wheel travel is 53.03 mm, and the motion of both points in the fixed frame is shown below.

<p align="center"><em>Table 3. Point motion at t = 0.125 s.</em></p>

| Quantity | W (wheel center) | D (upper ball joint) |
|:--|:--:|:--:|
| Position (y, z), mm | (774.15, 383.03) | (683.59, 529.75) |
| Velocity (y, z), mm/s | (−64.77, 333.22) | (−105.23, 308.24) |
| Acceleration (y, z), mm/s² | (47.57, −2093.66) | (227.87, −1997.79) |

The model assumes rigid links, ideal joints, a fixed chassis, and planar motion without steering or wheel spin. The spring, damper, and tire forces are not included, since the project focuses on prescribed motion rather than force analysis. The dimensions represent an estimated passenger-car suspension rather than a specific production vehicle.

## 8. Conclusion

The results show that the wheel center moves vertically and laterally as the suspension travels. The difference in control-arm lengths also causes the upright to rotate, changing the wheel alignment. In this model, compression produces negative camber and rebound produces positive camber. Comparing the motion of W and D demonstrates how translation and rotation occur together in a rigid body. This project connects the concepts covered in Dynamics to the motion of an automotive suspension.

## 9. AI Tools and Project Development

I selected the double-wishbone suspension and decided to focus on wheel motion and alignment during compression and rebound. I chose the two points of interest and developed the project approach with guidance from Claude and ChatGPT, asking for an outlined plan for the modeling, calculations, and simulation. I directed the CAD modeling process.

I used AI to help identify and understand the relevant Dynamics equations, including the relationships between position, velocity, and acceleration. I specified which quantities to analyze and asked Claude to generate the Python code for the calculations, graphs, and animatioN. I also requested checks for my hand calculations and analysis. Lastly, I was able to use AI to transfer parts of my project into GitHub.

---

### Repository contents

| Folder | Contents |
|:--|:--|
| `cad/` | CAD assembly and part files (STEP), meshes (STL), dimensioned drawing, render and SolidWorks import screenshot |
| `src/` | Python code for the geometry, kinematic analysis, simulation, graphs, animation and verification checks |
| `results/` | Numerical results (CSV/JSON), graphs, animation and verification summary |
| `tests/` | Automated tests |

To reproduce the results (Python 3.13, plus ffmpeg for the animation):

```bash
pip install -r requirements.txt
python run_all.py
```

`python run_all.py --no-render` skips the 3D renders and animation, which need an OpenGL display.
