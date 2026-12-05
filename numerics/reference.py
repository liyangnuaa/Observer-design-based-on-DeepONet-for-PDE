"""Smooth reference kernels on a characteristic grid, plus iterative shooting.

The characteristic-grid discretization avoids the alternating-grid artifacts
of the earlier diagonal-neighbor initialization.

P_theta_theta - P_epsilon_epsilon = lambda(epsilon) P on 0<=theta<=epsilon<=1.
Set xi=2-epsilon-theta, eta=epsilon-theta and F(xi,eta)=P(epsilon,theta).
Then F_xi_eta=lambda(1-(xi-eta)/2) F/4, F(eta,eta)=0, and
F(xi,0)=-0.5*integral_{1-xi/2}^1 lambda(s) ds.
Integrate over each characteristic cell with the 2D trapezoidal rule. The
unknown corner has a scalar implicit coefficient; each eta row is a stable
first-order recurrence evaluated by cumulative products and sums.

Derivatives are computed from the characteristic integral equation, avoiding
the amplification of differencing errors and any artificial zero extension.
All returned square-array entries outside the triangle are storage zeros;
always use `mask` when calculating losses or norms.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import cumulative_trapezoid, solve_ivp
from scipy.interpolate import CubicSpline
from scipy.linalg import expm
from scipy.optimize import least_squares


def coefficient(x, gamma=5.0):
    return 1.2 + 2*np.cos(gamma*np.arccos(np.clip(x, 0., 1.)))


def coefficient_derivative(x, gamma=5.0):
    x = np.clip(np.asarray(x, dtype=float), 0., 1.)
    t = np.arccos(x)
    value = np.full_like(x, 2*gamma**2)
    np.divide(2*gamma*np.sin(gamma*t), np.sin(t), out=value, where=t > 1e-10)
    return value


def coefficient_integral_to_one(x, gamma=5.0):
    """Exact integral of 1.2+2 cos(gamma acos(x)); real gamma is allowed."""
    x = np.clip(np.asarray(x, dtype=float), 0., 1.)
    t = np.arccos(x)
    value = 1.2*(1-x)
    for frequency in (1+gamma, 1-gamma):
        if abs(frequency) > 1e-14:
            value = value + 2*np.sin(frequency*t/2)**2/frequency
    return value


def solve_kernel(gamma=5.0, n=200, *, constant_lambda=None):
    """Return P and its first/second partials on an (n+1)^2 physical grid.

    O(n^2) storage and work; the characteristic-grid spacing is 1/n.
    `constant_lambda` is intended for analytic validation.
    """
    n = int(n)
    if n < 4:
        raise ValueError('n must be at least 4')
    h = 1./n
    xi = np.arange(2*n+1)*h
    eta = np.arange(n+1)*h
    difference_x = 1-np.arange(2*n+1)*h/2
    if constant_lambda is None:
        lam_difference = coefficient(difference_x, gamma)
        dlam_difference = coefficient_derivative(difference_x, gamma)
        base = -.5*coefficient_integral_to_one(1-xi/2, gamma)
    else:
        lam_difference = np.full(2*n+1, float(constant_lambda))
        dlam_difference = np.zeros(2*n+1)
        base = -float(constant_lambda)*xi/4
    F = np.zeros((n+1, 2*n+1))  # rows eta, columns xi
    F[0] = base
    q = h*h/16
    for j in range(1, n):
        indices = np.arange(j+1, 2*n-j+1)
        diff = indices-j
        denominator = 1-q*lam_difference[diff]
        a = (1+q*lam_difference[diff-1])/denominator
        b = ((1+q*lam_difference[diff+1])*F[j-1, indices]
             -(1-q*lam_difference[diff])*F[j-1, indices-1])/denominator
        products = np.cumprod(a)
        F[j, indices] = products*np.cumsum(b/products)
    J, I = np.indices(F.shape)
    valid = (I >= J) & (I+J <= 2*n)
    diff = np.clip(I-J, 0, 2*n)
    c = np.where(valid, lam_difference[diff]/4, 0.)
    c_xi = np.where(valid, -dlam_difference[diff]/8, 0.)
    H = c*F
    bprime = -lam_difference/4
    bsecond = dlam_difference/8
    Fxi = bprime[None, :] + cumulative_trapezoid(H, dx=h, axis=0, initial=0)
    Fxi[~valid] = 0
    diagonal = np.arange(n+1)
    Feta = -Fxi[diagonal, diagonal, None] + cumulative_trapezoid(H, dx=h, axis=1, initial=0)
    Feta[~valid] = 0
    Fxixi = bsecond[None, :] + cumulative_trapezoid(c_xi*F+c*Fxi, dx=h, axis=0, initial=0)
    Fxixi[~valid] = 0
    eta_integrand = -c_xi*F+c*Feta
    eta_integral = cumulative_trapezoid(eta_integrand, dx=h, axis=1, initial=0)
    # Its value at xi=eta is generally nonzero. Starting a cumulative integral
    # at xi=0 would otherwise add a spurious half-cell at the triangle edge.
    correction = np.zeros(n+1)
    correction[1:] = h*eta_integrand[diagonal[1:], diagonal[1:]]/2
    eta_integral -= correction[:, None]
    Fetaeta = -Fxixi[diagonal, diagonal, None] + eta_integral
    Fetaeta[~valid] = 0
    row, col = np.indices((n+1, n+1))
    mask = row >= col
    ii, jj = 2*n-row-col, row-col

    def physical(a):
        result = np.zeros((n+1, n+1))
        result[mask] = a[jj[mask], ii[mask]]
        return result

    P = physical(F)
    return {
        'x': np.linspace(0, 1, n+1), 'mask': mask, 'P': P,
        'P_epsilon': physical(-Fxi+Feta),
        'P_vartheta': physical(-Fxi-Feta),
        'P_epsilon_epsilon': physical(Fxixi-2*H+Fetaeta),
        'P_epsilon_vartheta': physical(Fxixi-Fetaeta),
        'P_vartheta_vartheta': physical(Fxixi+2*H+Fetaeta),
    }


def solve_delta(kernel, diffusion=2.):
    """Trapezoidal Nyström solve of the Volterra equation with correct weights."""
    x, P, Py = kernel['x'], kernel['P'], kernel['P_vartheta']
    h = x[1]-x[0]
    n = len(x)-1
    d = np.empty(n+1)
    rhs = diffusion*(P[:, 0]*P[0, 0]-Py[:, 0])
    d[0] = rhs[0]
    for i in range(1, n+1):
        integral = h*(P[i, 0]*d[0]/2+P[i, 1:i]@d[1:i])
        d[i] = (rhs[i]+integral)/(1-h*P[i, i]/2)
    Px, Pxy = kernel['P_epsilon'], kernel['P_epsilon_vartheta']
    d1 = np.empty_like(d)
    for i in range(n+1):
        integral = np.trapezoid(Px[i, :i+1]*d[:i+1], x[:i+1])
        d1[i] = P[i, i]*d[i]+integral+diffusion*(Px[i, 0]*P[0, 0]-Pxy[i, 0])
    # Differentiate a smooth integral-equation derivative, not corrupted data.
    d2 = np.gradient(d1, x, edge_order=2)
    return {'delta': d, 'delta_epsilon': d1, 'delta_epsilon_epsilon': d2}


def solve_lw_iterative(x, P00, delta, *, delay=1., diffusion=2., c=2.4,
                       p1=.02, rtol=2e-10, atol=2e-12):
    """Float64 iterative shooting: DOP853 integration + least-squares iterations.

    This is a new reference solver, not the historical Adam/Euler timing
    baseline. Lv is evaluated analytically; Lw(0) has two unknown components.
    """
    A = np.array([[.5, 0.], [.2, .7]])
    C = np.array([6.5, 9.8])
    eminus = expm(-delay*A)
    d_interp = CubicSpline(x, delta)
    calls = []

    def trajectory(a, dense=False):
        initial_slope = P00*a-p1*((a+C)@eminus)

        def rhs(s, y):
            value, slope = y[:2], y[2:]
            curvature = (c*value+float(d_interp(s))*a+value@A)/diffusion
            return np.r_[slope, curvature]

        sol = solve_ivp(rhs, (0., 1.), np.r_[a, initial_slope], method='DOP853',
                        rtol=rtol, atol=atol, dense_output=dense)
        if not sol.success:
            raise RuntimeError(sol.message)
        return sol

    def residual(a):
        sol = trajectory(a)
        value = sol.y[:2, -1]
        calls.append({'initial': a.tolist(), 'right_boundary_norm': float(np.linalg.norm(value)),
                      'integration_rhs_evaluations': sol.nfev})
        return value

    fit = least_squares(residual, np.array([.1, .2]), jac='3-point',
                        ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=30)
    if not fit.success or np.linalg.norm(fit.fun) > 1e-8:
        raise RuntimeError('Iterative shooting did not converge: '+fit.message)
    final = trajectory(fit.x, dense=True)
    sampled = final.sol(x).T
    Lw, dLw = sampled[:, :2], sampled[:, 2:]
    ddLw = (c*Lw+delta[:, None]*fit.x[None, :]+Lw@A)/diffusion
    Lv = np.stack([(fit.x+C)@expm(delay*A*(s-1)) for s in x])
    return {'Lw': Lw, 'Lw_epsilon': dLw, 'Lw_epsilon_epsilon': ddLw,
            'Lv': Lv, 'Lv_epsilon': delay*(Lv@A),
            'shooting': {'method': 'DOP853 plus iterative least_squares, float64; not historical Adam/Euler',
                         'initial': fit.x.tolist(), 'nfev': fit.nfev, 'calls': calls,
                         'final_right_boundary_norm': float(np.linalg.norm(Lw[-1])),
                         'boundary_identity_residual': float(np.linalg.norm(p1*Lv[0]-P00*Lw[0]+dLw[0]))}}


def solve_reference(gamma=5., n=200, *, refinement=1, include_lw=True, delay=1.):
    """Return one reference case; n is the number of output intervals.

    Solve on n*refinement intervals, then restrict all values and derivatives
    to the same n+1 output nodes. P is stored as epsilon x vartheta.
    """
    n, refinement = int(n), int(refinement)
    if refinement < 1:
        raise ValueError('refinement must be positive')
    result = solve_kernel(gamma, n*refinement)
    result.update(solve_delta(result))
    if include_lw:
        result.update(solve_lw_iterative(result['x'], result['P'][0, 0], result['delta'], delay=delay))
    fine_size = n*refinement+1
    for key, value in list(result.items()):
        if isinstance(value, np.ndarray) and len(value) == fine_size:
            result[key] = value[::refinement, ::refinement] if value.shape == (fine_size, fine_size) else value[::refinement]
    result['lambda'] = coefficient(result['x'], gamma)
    result['metadata'] = {'gamma': float(gamma), 'delay': float(delay), 'output_intervals': n,
                          'fine_intervals': n*refinement, 'reference_method': 'Characteristic-cell trapezoidal Goursat + Volterra Nyström',
                          'derivatives': 'P via characteristic integral identities; delta first derivative via Volterra identity, second via finite differences of the smooth first derivative'}
    return result
