import numpy as np
from loupe.physics.allocation import mixer_command
from loupe.physics.phys_model import Theta, predict, thrust


def test_mixer_torque_roundtrip():
    """Torque produced by the mixer command has the sign of the demand."""
    th = Theta(a1=20.0, a2=0.0, b_r=100, b_p=100, b_y=10)
    for k, name in enumerate(["roll", "pitch", "yaw"]):
        ctrl = np.zeros(4)
        ctrl[3] = 0.5
        ctrl[k] = 0.05
        u = mixer_command(ctrl)
        y = predict(np.zeros(3), np.zeros(3), u, th)
        assert y[3 + k] > 0, name
        others = [j for j in range(3) if j != k]
        assert np.allclose(y[3:][others], 0, atol=1e-9)


def test_hover_force():
    th = Theta(a1=20.0, a2=0.0)
    u = np.full(4, 9.81 / (4 * 20.0))
    y = predict(np.zeros(3), np.zeros(3), u, th)
    assert np.isclose(y[2], -9.81) and np.allclose(y[[0, 1, 3, 4, 5]], 0)


def test_thrust_quadratic():
    th = Theta(a1=10.0, a2=5.0)
    assert np.isclose(thrust(np.array([0.5]), th)[0], 10 * 0.5 + 5 * 0.25)
