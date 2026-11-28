"""Core implementation of the classical fourth-order Runge-Kutta method.

The integrator works on plain Python callables so that it can be dropped into
scripts without pulling in NumPy or any other dependency. State vectors are
plain lists of floats; the derivative function receives the current time and a
list of state values and must return a list of the same length.

Why lists and not tuples? Lists keep the contract simple: every function in
this module returns a fresh list, so callers can mutate the result without
affecting the integrator's internal buffers. Tuples would also work but would
force unnecessary copying at every stage.
"""

from __future__ import annotations

from typing import Callable, List, Sequence

State = List[float]
Derivative = Callable[[float, Sequence[float]], Sequence[float]]


def _as_list(values: Sequence[float], expected_len: int, label: str) -> State:
    """Materialise *values* as a list of floats and check its length.

    The length check is done here rather than at every call site so that a
    mismatched derivative surfaces as a clear ValueError instead of an
    IndexError deep inside the Runge-Kutta stages.
    """
    out = [float(v) for v in values]
    if len(out) != expected_len:
        raise ValueError(
            f"{label} returned {len(out)} value(s), expected {expected_len}"
        )
    return out


def rk4_step(
    f: Derivative,
    t: float,
    y: Sequence[float],
    h: float,
) -> State:
    """Advance the system one step of size *h* using the classical RK4 scheme.

    Parameters
    ----------
    f:
        Derivative function ``f(t, y) -> dy/dt``. It must accept the current
        time as a float and the state as a sequence of floats, and return a
        sequence of the same length.
    t:
        Current time.
    y:
        Current state vector. The input sequence is not mutated.
    h:
        Step size. May be negative; the method is symmetric in that sense.

    Returns
    -------
    list of float
        The state at ``t + h``.

    Raises
    ------
    ValueError
        If *y* is empty or if *f* returns a vector of the wrong length.
    """
    if len(y) == 0:
        raise ValueError("state vector must not be empty")

    n = len(y)
    y0 = _as_list(y, n, "initial state")

    k1 = _as_list(f(t, y0), n, "derivative f")
    y2 = [y0[i] + 0.5 * h * k1[i] for i in range(n)]
    k2 = _as_list(f(t + 0.5 * h, y2), n, "derivative f")
    y3 = [y0[i] + 0.5 * h * k2[i] for i in range(n)]
    k3 = _as_list(f(t + 0.5 * h, y3), n, "derivative f")
    y4 = [y0[i] + h * k3[i] for i in range(n)]
    k4 = _as_list(f(t + h, y4), n, "derivative f")

    return [
        y0[i] + (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])
        for i in range(n)
    ]


def integrate(
    f: Derivative,
    t0: float,
    y0: Sequence[float],
    h: float,
    steps: int,
) -> List[State]:
    """Integrate *steps* fixed steps of size *h* starting at ``(t0, y0)``.

    The returned list has length ``steps + 1``: element 0 is the initial state
    and element *i* is the state after *i* steps. Returning the initial state
    as part of the trajectory avoids a special case in callers that want to
    plot or compare against the starting point.

    Parameters
    ----------
    f:
        Derivative function, as in :func:`rk4_step`.
    t0:
        Initial time.
    y0:
        Initial state vector. The input sequence is not mutated.
    h:
        Step size. Must be non-zero.
    steps:
        Number of steps to take. Must be non-negative.

    Returns
    -------
    list of list of float
        Trajectory of states, starting with a copy of *y0*.

    Raises
    ------
    ValueError
        If *steps* is negative, *h* is zero, or *y0* is empty.
    """
    if steps < 0:
        raise ValueError("steps must be non-negative")
    if h == 0.0:
        raise ValueError("step size h must be non-zero")
    if len(y0) == 0:
        raise ValueError("state vector must not be empty")

    n = len(y0)
    states: List[State] = [_as_list(y0, n, "initial state")]
    t = float(t0)
    y = states[0]
    for _ in range(steps):
        y = rk4_step(f, t, y, h)
        t += h
        states.append(y)
    return states
