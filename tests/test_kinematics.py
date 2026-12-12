"""pytest wrapper around the verification checks (run:  pytest -q tests/)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import geometry as g      # noqa: E402
import kinematics as k    # noqa: E402


@pytest.fixture(scope="module")
def sol():
    return k.solve(k.default_time())


def test_design_position_reproduced(sol):
    for n in "CDW":
        assert np.allclose(sol.pos[n][0], g.P(n), atol=1e-9)


def test_link_lengths_constant(sol):
    P = sol.pos
    assert np.allclose(np.linalg.norm(P["C"] - g.A, axis=1), g.L2, atol=1e-9)
    assert np.allclose(np.linalg.norm(P["D"] - P["C"], axis=1), g.L3, atol=1e-9)
    assert np.allclose(np.linalg.norm(P["D"] - g.B, axis=1), g.L4, atol=1e-9)
    assert np.allclose(np.linalg.norm(P["W"] - P["C"], axis=1), g.P_CW, atol=1e-9)


def test_joint_D_connected_and_input_tracked(sol):
    assert np.allclose(sol.pos["D"], sol.pos["D_via_UCA"], atol=1e-9)
    assert np.allclose(sol.pos["W"][:, 1] - g.W0[1], sol.s, atol=1e-9)


def test_velocity_acceleration_match_finite_differences():
    h, t = 1e-4, np.linspace(0.05, 0.95, 19)
    sp, s0, sm = k.solve(t + h), k.solve(t), k.solve(t - h)
    for n in "CDW":
        assert np.allclose((sp.pos[n] - sm.pos[n]) / (2 * h), s0.vel[n], rtol=0, atol=1e-4)
        assert np.allclose((sp.vel[n] - sm.vel[n]) / (2 * h), s0.acc[n], rtol=0, atol=1e-3)


def test_two_path_and_rigid_body_consistency(sol):
    assert np.allclose(sol.vel["D"], sol.vel["D_via_UCA"], atol=1e-9)
    assert np.allclose(sol.acc["D"], sol.acc["D_via_UCA"], atol=1e-8)
    dv, dr = sol.vel["D"] - sol.vel["W"], sol.pos["D"] - sol.pos["W"]
    assert np.max(np.abs(np.sum(dv * dr, axis=1))) < 1e-7


def test_instant_centre(sol):
    for i in range(0, len(sol.t), 20):
        ic = k.instant_centre(sol.pos["C"][i], sol.pos["D"][i])
        assert np.allclose(sol.vel["W"][i], k.cross_x(sol.qd[i, 1], sol.pos["W"][i] - ic), atol=1e-7)


def test_closed_form_fourbar(sol):
    for i in range(0, len(sol.t), 10):
        th3, th4, _ = k.fourbar_closed_form(sol.q[i, 0])
        assert abs(th3 - sol.q[i, 1]) < 1e-10 and abs(th4 - sol.q[i, 2]) < 1e-10


def test_coarse_grid_stays_on_branch():
    t = np.linspace(0, g.T_END, 3)
    ref = np.array([k.solve(np.array([tt])).q[0] for tt in t])
    assert np.allclose(k.solve(t).q, ref, atol=1e-10)


def test_symbolic_matches_code():
    import derive_symbolic as ds
    r = ds.numeric_check(n_samples=50)
    assert r["max_abs_diff_J"] < 1e-9 and r["max_abs_diff_gamma"] < 1e-7
    assert r["rigid_body_velocity_identity_zero"] and r["rigid_body_acceleration_identity_zero"]


def test_camber_signs(sol):
    # short-long-arm geometry: negative camber in bump, positive in rebound
    assert sol.camber_deg[np.argmax(sol.s)] < 0 < sol.camber_deg[np.argmin(sol.s)]
