"""Tests for mini_runge_kutta_integrator.

These tests exercise the public API only: ``rk4_step`` and ``integrate``.
They check convergence on a linear ODE, exactness on a constant derivative,
and the documented error cases. No wall-clock time is involved.
"""

import math
import unittest

from mini_runge_kutta_integrator import integrate, rk4_step


class TestRk4Step(unittest.TestCase):
    def test_exponential_growth_single_step(self):
        # dy/dt = y, y(0) = 1. The exact solution is exp(t).
        # RK4 with h = 0.1 has a known local error; we check it is close.
        def f(t, y):
            return [y[0]]

        y1 = rk4_step(f, 0.0, [1.0], 0.1)
        self.assertEqual(len(y1), 1)
        self.assertAlmostEqual(y1[0], math.exp(0.1), places=5)

    def test_constant_derivative_is_exact(self):
        # dy/dt = 2. RK4 integrates constants exactly because all stages agree.
        def f(t, y):
            return [2.0]

        y1 = rk4_step(f, 0.0, [0.0], 0.25)
        self.assertAlmostEqual(y1[0], 0.5, places=12)

    def test_linear_derivative_is_exact(self):
        # dy/dt = t, y(0) = 0. Exact solution y(t) = t^2 / 2.
        # RK4 is exact for polynomials up to degree 4, so this must match.
        def f(t, y):
            return [t]

        y1 = rk4_step(f, 0.0, [0.0], 0.5)
        self.assertAlmostEqual(y1[0], 0.125, places=12)

    def test_does_not_mutate_input_state(self):
        def f(t, y):
            return [y[0], y[1]]

        y0 = [1.0, 2.0]
        rk4_step(f, 0.0, y0, 0.1)
        self.assertEqual(y0, [1.0, 2.0])

    def test_negative_step_is_allowed(self):
        # The method is symmetric; stepping backwards should undo a forward
        # step for a linear ODE to within round-off.
        def f(t, y):
            return [y[0]]

        y1 = rk4_step(f, 0.0, [1.0], 0.1)
        y0 = rk4_step(f, 0.1, y1, -0.1)
        self.assertAlmostEqual(y0[0], 1.0, places=6)

    def test_empty_state_raises(self):
        def f(t, y):
            return []

        with self.assertRaises(ValueError):
            rk4_step(f, 0.0, [], 0.1)

    def test_wrong_length_derivative_raises(self):
        def f(t, y):
            return [1.0, 2.0]

        with self.assertRaises(ValueError):
            rk4_step(f, 0.0, [3.0], 0.1)


class TestIntegrate(unittest.TestCase):
    def test_trajectory_length_and_first_element(self):
        def f(t, y):
            return [y[0]]

        traj = integrate(f, 0.0, [1.0], 0.1, 5)
        self.assertEqual(len(traj), 6)
        self.assertEqual(traj[0], [1.0])

    def test_trajectory_matches_manual_iteration(self):
        def f(t, y):
            return [y[0]]

        traj = integrate(f, 0.0, [1.0], 0.1, 3)
        y = [1.0]
        t = 0.0
        manual = [list(y)]
        for _ in range(3):
            y = rk4_step(f, t, y, 0.1)
            t += 0.1
            manual.append(list(y))
        self.assertEqual(traj, manual)

    def test_harmonic_oscillator_energy_is_preserved(self):
        # dy/dt = v, dv/dt = -y. The exact solution conserves y^2 + v^2.
        # RK4 is not symplectic, so energy drifts slightly; we only require
        # a loose bound over a short integration.
        def f(t, y):
            return [y[1], -y[0]]

        traj = integrate(f, 0.0, [1.0, 0.0], 0.01, 100)
        y, v = traj[-1]
        energy = y * y + v * v
        self.assertAlmostEqual(energy, 1.0, places=4)

    def test_zero_steps_returns_initial_state_only(self):
        def f(t, y):
            return [y[0]]

        traj = integrate(f, 0.0, [1.0], 0.1, 0)
        self.assertEqual(traj, [[1.0]])

    def test_zero_step_size_raises(self):
        def f(t, y):
            return [y[0]]

        with self.assertRaises(ValueError):
            integrate(f, 0.0, [1.0], 0.0, 1)

    def test_negative_steps_raises(self):
        def f(t, y):
            return [y[0]]

        with self.assertRaises(ValueError):
            integrate(f, 0.0, [1.0], 0.1, -1)

    def test_empty_initial_state_raises(self):
        def f(t, y):
            return []

        with self.assertRaises(ValueError):
            integrate(f, 0.0, [], 0.1, 1)

    def test_does_not_mutate_initial_state(self):
        def f(t, y):
            return [y[0]]

        y0 = [1.0]
        integrate(f, 0.0, y0, 0.1, 3)
        self.assertEqual(y0, [1.0])


if __name__ == "__main__":
    unittest.main()
