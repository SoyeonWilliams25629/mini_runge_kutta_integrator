"""Fixed-step fourth-order Runge-Kutta integrator for plain Python callables.

Exports:
    rk4_step: Advance one fixed step of size h.
    integrate: Integrate over a fixed number of steps, returning states.
"""

from .core import rk4_step, integrate

__all__ = ["rk4_step", "integrate"]
