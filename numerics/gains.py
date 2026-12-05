"""Shared problem parameters and final observer-gain assembly.

Reference construction and historical iterative shooting are implemented in
separate modules. Both methods use the gain assembly below.
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm


@dataclass
class GainProblem:
    gamma: float = 5.0
    diffusion: float = 2.0
    c: float = 2.4
    delay: float = 1.0
    p1: float = 0.02
    intervals: int = 200
    refinement: int = 10

    def __post_init__(self):
        self.x = np.linspace(0, 1, self.intervals + 1)
        self.fine_x = np.linspace(0, 1, self.intervals * self.refinement + 1)
        self.A = np.array([[0.5, 0.0], [0.2, 0.7]], dtype=np.float64)
        self.C = np.array([6.5, 9.8], dtype=np.float64)
        self.px = np.array([7.3247, -3.5530], dtype=np.float64)
        # These depend only on fixed problem parameters and the query grid.
        # The same setup is reused by both methods, outside timed evaluation.
        self.expA = np.stack([expm(self.delay * self.A * (q - 1)) for q in self.x])
        self.mask = np.tri(self.intervals + 1, dtype=bool)

    def coefficient(self, x):
        return 1.2 + 2 * np.cos(self.gamma * np.arccos(x))


def assemble_gains(P, Lw, Lv, problem):
    f = Lw @ problem.px
    integrand = P * f[None, :] * problem.mask
    # Exact trapezoid weights on [0,x_i], not [0,1] with a spurious half cell.
    integral = np.trapezoid(integrand, x=problem.x, axis=1)
    integral[:-1] -= np.diag(integrand)[:-1]*(problem.x[1]-problem.x[0])/2
    pa = P[:, 0]*problem.diffusion*problem.p1 + f - integral
    pb = Lv @ problem.px
    return pa, pb
