"""Spatial estimation-error norms in Theorem 2 (arrays: space x time).

The upstream names uhatarr/vhatarr/Xhatarr denote the *error-system*
trajectories obtained with DeepONet gains, not the estimated plant states.
Do not subtract these arrays from uarr/varr/Xarr to test Theorem 2.
"""
import numpy as np


def spatial_error_norms(u_error, v_error, X_error, x):
    """Return unsquared H1(u), L2(v), Euclidean(X), and total squared energy.

    Spatial derivatives use centered second-order differences internally and
    second-order one-sided differences at the two endpoints. Integrals use
    composite trapezoidal quadrature over the actual spatial coordinates.
    Neither smoothing, normalization, nor a positive plotting floor is used.
    """
    u = np.asarray(u_error, dtype=np.float64)
    v = np.asarray(v_error, dtype=np.float64)
    ode = np.asarray(X_error, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or x.size < 3 or np.any(np.diff(x) <= 0):
        raise ValueError("x must contain at least three increasing coordinates")
    if u.ndim != 2 or v.shape != u.shape or u.shape[0] != x.size:
        raise ValueError("u_error and v_error must have shape (len(x), n_times)")
    if ode.ndim != 2 or ode.shape[1] != u.shape[1]:
        raise ValueError("X_error must have shape (n_ode_states, n_times)")
    if not all(np.all(np.isfinite(a)) for a in (u, v, ode, x)):
        raise ValueError("Non-finite trajectory or coordinate values")
    integrate = getattr(np, "trapezoid", None)
    if integrate is None:
        integrate = np.trapz
    ux = np.gradient(u, x, axis=0, edge_order=2)
    u_l2_sq = integrate(u * u, x=x, axis=0)
    u_h1_sq = u_l2_sq + integrate(ux * ux, x=x, axis=0)
    v_l2_sq = integrate(v * v, x=x, axis=0)
    X_l2_sq = np.sum(ode * ode, axis=0)
    return {
        "u_H1": np.sqrt(u_h1_sq),
        "v_L2": np.sqrt(v_l2_sq),
        "X_l2": np.sqrt(X_l2_sq),
        "u_L2": np.sqrt(u_l2_sq),
        "energy": u_h1_sq + v_l2_sq + X_l2_sq,
    }


def save_norm_csv(path, t, traditional, deeponet):
    """Export every time sample, including t=0, without rounding the data."""
    keys = ("u_H1", "v_L2", "X_l2", "u_L2", "energy")
    columns = [np.asarray(t)]
    header = ["time"]
    for name, norms in (("traditional", traditional), ("deeponet", deeponet)):
        for key in keys:
            columns.append(norms[key])
            header.append(name + "_" + key)
    np.savetxt(path, np.column_stack(columns), delimiter=",",
               header=",".join(header), comments="", fmt="%.17e")
