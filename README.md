# mini_runge_kutta_integrator

A fixed-step fourth-order Runge-Kutta integrator that works on plain Python callables and lists of floats, with no third-party dependencies.

## Usage

```python
from mini_runge_kutta_integrator import rk4_step, integrate

# dy/dt = y, y(0) = 1 -> y(t) = exp(t)
def f(t, y):
    return [y[0]]

# One step of size 0.1
y1 = rk4_step(f, 0.0, [1.0], 0.1)
print(y1)  # [1.105170...]

# A full trajectory of 10 steps, including the initial state
traj = integrate(f, 0.0, [1.0], 0.1, 10)
print(traj[0])   # [1.0]
print(traj[-1])  # [2.718...]
```

## Why this exists

Most ODE integrators in Python live inside a numerical stack that must be installed. That is fine for research, but it is a problem for small scripts, teaching examples, and environments where installing packages is not possible. This library is the smallest useful thing: the classical RK4 update, a fixed step count, and a trajectory list.

The trade-off is deliberate. There is no adaptive step control, no dense output, no event detection, and no support for complex numbers. Those features are what make general-purpose integrators large. If you need them, use one of those libraries. If you need a readable RK4 that you can paste into a file and run, this is the one.

## The awkward edge

The derivative function must return a sequence whose length matches the state vector. If it does not, the integrator raises `ValueError` with the expected and actual lengths rather than silently broadcasting or indexing out of range. This is the most common mistake when writing a new system: forgetting that the state has two components and returning only one. The error message tells you exactly which call failed.

A second edge: `integrate` returns `steps + 1` states, not `steps`. The first element is a copy of the initial state. This is intentional so that the trajectory can be plotted or compared without prepending the starting point by hand.

## API

- `rk4_step(f, t, y, h) -> list[float]`
  Advance one step of size `h`. `f` is called as `f(t, y)` and must return a sequence of the same length as `y`. The input `y` is not mutated. `h` may be negative.
- `integrate(f, t0, y0, h, steps) -> list[list[float]]`
  Take `steps` fixed steps of size `h` starting at `(t0, y0)`. Returns `steps + 1` states. `steps` must be non-negative and `h` must be non-zero.
