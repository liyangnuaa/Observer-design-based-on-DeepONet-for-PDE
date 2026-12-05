"""Absolute finite-grid kernel-error norms and boundary residual diagnostics.

These discrete quantities do not certify continuous Sobolev error bounds.
No smoothing, boundary projection, or array normalization is applied.
"""
import math

import numpy as np


def derivatives_1d(f, h):
    """Second-order finite differences along axis 0, including endpoints."""
    f = np.asarray(f, dtype=np.float64)
    if len(f) < 4:
        raise ValueError("Four samples are needed for the boundary D2 stencil")
    d1, d2 = np.empty_like(f), np.empty_like(f)
    d1[1:-1] = (f[2:] - f[:-2]) / (2 * h)
    d1[0] = (-3*f[0] + 4*f[1] - f[2]) / (2*h)
    d1[-1] = (3*f[-1] - 4*f[-2] + f[-3]) / (2*h)
    d2[1:-1] = (f[:-2] - 2*f[1:-1] + f[2:]) / h**2
    d2[0] = (2*f[0] - 5*f[1] + 4*f[2] - f[3]) / h**2
    d2[-1] = (2*f[-1] - 5*f[-2] + 4*f[-3] - f[-4]) / h**2
    return d1, d2


POWERS = [(a, degree-a) for degree in range(4) for a in range(degree+1)]


def corner_polynomial(f, upper):
    """Interpolate a cubic on the ten nearest valid triangular corner nodes."""
    n = len(f)-1
    nodes = ([(i, j) for i in range(4) for j in range(i+1)] if not upper
             else [(i, j) for j in range(4) for i in range(j+1)])
    V = np.array([[s**a * t**b for a, b in POWERS] for s, t in nodes], float)
    values = [f[n-s, n-t] if upper else f[s, t] for s, t in nodes]
    return np.linalg.solve(V, values)


def polynomial_derivative(coeff, s, t, order, h, upper):
    dx, dy = order
    value = 0.0
    for c, (a, b) in zip(coeff, POWERS):
        if a >= dx and b >= dy:
            value += (c * math.factorial(a)/math.factorial(a-dx)
                      * math.factorial(b)/math.factorial(b-dy)
                      * s**(a-dx) * t**(b-dy))
    return value * (-1 if upper else 1)**(dx+dy) / h**(dx+dy)


def triangle_derivatives(f, h):
    """All first/second partials; every stencil stays in j <= i.

    Pure partials use 1D axis stencils. Mixed partials use tensor products of
    3-point D1 stencils on valid 3x3 rectangles nearest to a centered stencil.
    At corner nodes where there are insufficient axial/rectangular samples,
    use a local degree-3 triangular interpolant (ten nodes, no least squares).
    """
    f = np.asarray(f, dtype=np.float64)
    n = len(f)-1
    assert f.shape == (n+1, n+1) and n >= 6
    result = {key: np.full_like(f, np.nan) for key in ("x", "y", "xx", "xy", "yy")}
    corner = [corner_polynomial(f, False), corner_polynomial(f, True)]
    for j in range(n-2):
        result["x"][j:, j], result["xx"][j:, j] = derivatives_1d(f[j:, j], h)
    for i in range(3, n+1):
        result["y"][i, :i+1], result["yy"][i, :i+1] = derivatives_1d(f[i, :i+1], h)
    weights = np.array([[-1.5, 2, -.5], [-.5, 0, .5], [.5, -2, 1.5]]) / h
    orders = {"x": (1, 0), "y": (0, 1), "xx": (2, 0), "xy": (1, 1), "yy": (0, 2)}
    for i in range(n+1):
        for j in range(i+1):
            candidates = []
            for a in range(max(0, i-2), min(i, n-2)+1):
                for b in range(max(0, j-2), min(j, n-2)+1):
                    if a >= b+2:
                        candidates.append((abs(a+1-i)+abs(b+1-j), a, b))
            if candidates:
                _, a, b = min(candidates)
                result["xy"][i, j] = weights[i-a] @ f[a:a+3, b:b+3] @ weights[j-b]
            for key in orders:
                if not np.isfinite(result[key][i, j]):
                    upper = i+j > n
                    s, t = (n-i, n-j) if upper else (i, j)
                    assert max(s, t) <= 3, "Fallback must be confined to a corner"
                    result[key][i, j] = polynomial_derivative(corner[int(upper)], s, t, orders[key], h, upper)
    return result


def triangle_integral(f, x):
    inner = np.array([np.trapezoid(f[i, :i+1], x[:i+1]) for i in range(len(x))])
    return float(np.trapezoid(inner, x))


def norm_1d(error, x):
    h = x[1]-x[0]
    d1, d2 = derivatives_1d(error, h)
    def magnitude(a):
        return np.abs(a) if a.ndim == 1 else np.linalg.norm(a, axis=1)
    terms = {"value": magnitude(error), "d1": magnitude(d1), "d2": magnitude(d2)}
    maxima = {k: float(np.max(v)) for k, v in terms.items()}
    return {
        "Linf": maxima["value"],
        "H1_h": float(np.sqrt(np.trapezoid(terms["value"]**2 + terms["d1"]**2, x))),
        "W2inf_h": max(maxima.values()),
        "term_maxima": maxima,
        "term_max_locations": {k: float(x[np.argmax(v)]) for k, v in terms.items()},
    }


def norm_triangle(error, x):
    h = x[1]-x[0]
    mask = np.tri(len(x), dtype=bool)
    d = triangle_derivatives(error, h)
    terms = {"value": error, **d}
    maxima = {k: float(np.max(np.abs(v[mask]))) for k, v in terms.items()}
    locations = {}
    for k, a in terms.items():
        i, j = np.unravel_index(np.nanargmax(np.where(mask, np.abs(a), np.nan)), a.shape)
        locations[k] = [float(x[i]), float(x[j])]
    return {
        "Linf": maxima["value"],
        "H1_h": float(np.sqrt(triangle_integral(error**2 + d["x"]**2 + d["y"]**2, x))),
        "W2inf_h": max(maxima.values()),
        "term_maxima": maxima,
        "term_max_locations": locations,
    }


def residual(P, Lw, Lv, h, p1):
    d1, _ = derivatives_1d(Lw, h)
    common = p1*Lv[0] - P[0, 0]*Lw[0]
    second = common + d1[0]
    first = common + (Lw[1]-Lw[0])/h
    return {"second_order": {"components": second.tolist(), "norm2": float(np.linalg.norm(second))},
            "original_forward_difference": {"components": first.tolist(), "norm2": float(np.linalg.norm(first))}}


def validate():
    """Analytic checks protect domain, vector convention, and boundary formulas."""
    x = np.linspace(0, 1, 21)
    h = x[1]-x[0]
    X, Y = np.meshgrid(x, x, indexing="ij")
    mask = np.tri(len(x), dtype=bool)
    f = 2 + 3*X - 4*Y + 5*X**2 + 6*X*Y + 7*Y**2
    expected = {"x": 3+10*X+6*Y, "y": -4+6*X+14*Y,
                "xx": np.full_like(X, 10), "xy": np.full_like(X, 6), "yy": np.full_like(X, 14)}
    d = triangle_derivatives(f, h)
    max_error = max(float(np.max(np.abs(d[k][mask]-expected[k][mask]))) for k in d)
    assert max_error < 2e-9, max_error
    poisoned = f.copy()
    poisoned[~mask] = np.nan
    d_poisoned = triangle_derivatives(poisoned, h)
    for k in d:
        np.testing.assert_array_equal(d[k][mask], d_poisoned[k][mask])
    assert abs(triangle_integral(np.ones_like(f), x)-.5) < 1e-14
    # Exact H1 norm squared for e=x on the triangle is 1/4 + 1/2 = 3/4.
    errors = []
    for size in (21, 41):
        q = np.linspace(0, 1, size)
        Q = np.broadcast_to(q[:, None], (size, size))
        errors.append(abs(norm_triangle(Q, q)["H1_h"]**2 - .75))
    assert 3.99 < errors[0]/errors[1] < 4.01
    q = np.column_stack((x*x, 2*x*x))
    d1, d2 = derivatives_1d(q, h)
    np.testing.assert_allclose(d1, np.column_stack((2*x, 4*x)), atol=1e-12)
    np.testing.assert_allclose(d2, np.tile([2., 4.], (len(x), 1)), atol=1e-10)
    np.testing.assert_allclose(norm_1d(q, x)["Linf"], np.sqrt(5), atol=1e-14)
    np.testing.assert_allclose(norm_1d(q, x)["W2inf_h"], np.sqrt(20), atol=1e-10)
    # A manufactured exact boundary identity must have zero residual.
    Lw = np.column_stack((1+2*x+3*x*x, 2-x+4*x*x))
    P = np.full((len(x), len(x)), 0.7)
    Lv = np.zeros_like(Lw)
    Lv[0] = (0.7*Lw[0] - np.array([2., -1.]))/.02
    assert residual(P, Lw, Lv, h, .02)["second_order"]["norm2"] < 1e-12
    return {"triangle_quadratic_max_derivative_error": max_error,
            "outside_triangle_poison_test": "passed; upper-triangle NaNs have no effect",
            "triangle_H1_quadrature_convergence_ratio": errors[0]/errors[1],
            "vector_norm_and_endpoint_derivatives": "passed",
            "manufactured_boundary_identity": "passed"}
