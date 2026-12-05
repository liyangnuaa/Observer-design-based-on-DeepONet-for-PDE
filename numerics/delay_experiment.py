"""Frozen-profile delay sensitivity, simulation, and plotting helpers.

For each known delay, analytic Lv and the shared reference-based ODE
injection gain are updated. No delay-conditioned network is trained here.
"""
import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from numerics.error_norms import spatial_error_norms
from numerics.dynamics import ErrorDynamics
from numerics.gains import GainProblem, assemble_gains

DELAYS = (0.5, 1.0, 2.0, 3.0)
METHODS = ('traditional', 'deeponet_frozen')
NORM_KEYS = ('u_H1', 'v_L2', 'X_l2')
T_FINAL = 40.0
DT = 0.001
SAMPLE_DT = 0.01


def source_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')


def pole_placement(A, Lv0):
    """Notebook's 2x2 pole-placement equations, evaluated in float64."""
    a11, a12 = A[0]
    a21, a22 = A[1]
    l1, l2 = Lv0
    left = np.array([[l1, l2], [a21*l2-a22*l1, a12*l1-a11*l2]])
    right = np.array([a11+a22+2.5, 1.5+a12*a21-a11*a22])
    px = np.linalg.solve(left, right)
    poles = np.linalg.eigvals(A-np.outer(px, Lv0))
    np.testing.assert_allclose(np.sort(poles), [-1.5, -1.0], atol=2e-10, rtol=0)
    return px, poles


def construct_gains(delay, reference, frozen):
    problem = GainProblem(delay=delay, intervals=200)
    np.testing.assert_allclose(reference['x'], problem.x, atol=1e-14, rtol=0)
    np.testing.assert_allclose(frozen['x'], problem.x, atol=1e-14, rtol=0)
    px, poles = pole_placement(problem.A, reference['Lv'][0])
    problem.px = px
    Lvhat = np.stack([(frozen['Lw'][0]+problem.C) @ expm(problem.A*delay*(q-1))
                      for q in problem.x])
    numerical_gains = assemble_gains(reference['P'], reference['Lw'], reference['Lv'], problem)
    neural_gains = assemble_gains(frozen['P'], frozen['Lw'], Lvhat, problem)
    # Independent rowwise quadrature, including exactly zero interval at x=0.
    checks = {}
    for name, values, Lv, assembled in (
        ('traditional', reference, reference['Lv'], numerical_gains),
        ('deeponet_frozen', frozen, Lvhat, neural_gains),
    ):
        f = values['Lw']@px
        integral = np.array([np.trapezoid(values['P'][i, :i+1]*f[:i+1], problem.x[:i+1])
                             for i in range(len(problem.x))])
        pa = values['P'][:, 0]*problem.diffusion*problem.p1+f-integral
        pb = Lv@px
        np.testing.assert_allclose(assembled[0], pa, rtol=2e-13, atol=2e-13)
        np.testing.assert_allclose(assembled[1], pb, rtol=2e-13, atol=2e-13)
        checks[name+'_rowwise_quadrature_max_abs_difference'] = float(np.max(abs(assembled[0]-pa)))
    return {'traditional': numerical_gains, 'deeponet_frozen': neural_gains}, px, poles, Lvhat, checks


def trajectory_metrics(t, norms, margin):
    total = np.sqrt(norms['energy'])
    relative = total/total[0]
    violating = np.flatnonzero(relative > 0.01)
    if not len(violating):
        settling = 0.0
    elif violating[-1]+1 < len(t):
        settling = float(t[violating[-1]+1])
    else:
        settling = None
    i30 = int(np.argmin(abs(t-30.)))
    assert abs(t[i30]-30.) < 1e-12
    metrics = {
        'norm_ratio_at_T': float(relative[-1]),
        'norm_ratio_at_30': float(relative[i30]),
        'peak_norm_ratio': float(relative.max()),
        'peak_time': float(t[np.argmax(relative)]),
        'settling_time_1percent': settling,
        'settling_observed_within_window': settling is not None,
        **margin,
        'positive_discrete_margin': bool(margin['decay_margin_per_time'] > 0),
    }
    return metrics, relative


def simulate(delay, pa, pb, px, *, dt=DT, intervals=200):
    dynamics = ErrorDynamics(delay, pa, pb, px, dt=dt, intervals=intervals)
    t, u, v, X = dynamics.trajectory(T=T_FINAL, sample_dt=SAMPLE_DT)
    norms = spatial_error_norms(u, v, X, dynamics.x)
    margin = dynamics.numerical_margin()
    metrics, relative = trajectory_metrics(t, norms, margin)
    return dynamics.x, t, u, v, X, norms, metrics, relative


def relative_curve_changes(test, reference):
    changes = {}
    for key in NORM_KEYS:
        denominator = np.linalg.norm(reference[key])
        changes[key] = float(np.linalg.norm(test[key]-reference[key])/denominator)
    return changes


def write_table(out, report):
    records = []
    lines = []
    for delay in report['protocol']['delays']:
        m = report['cases'][str(delay)]['methods']['deeponet_frozen']
        records.append({'D': delay, 'peak_norm_ratio': m['peak_norm_ratio'],
                        'settling_time_1percent': m['settling_time_1percent'],
                        'decay_margin_per_time': m['decay_margin_per_time'],
                        'norm_ratio_at_T': m['norm_ratio_at_T']})
        settling = '--' if m['settling_time_1percent'] is None else f"{m['settling_time_1percent']:.2f}"
        lines.append(f"{delay:g} & {m['peak_norm_ratio']:.2f} & {settling} & {m['decay_margin_per_time']:.3f}" + r" \\")
    save_json(out/'table3_values.json', records)
    with (out/'table3_values.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
    table = r'''\begin{table}[htbp]
\color{blue}\centering
\caption{Sensitivity of the fixed $D=1$ learned profiles to the known delay.
The numerical reference and the shared injection vector are updated for each delay.
A dash indicates that the one-percent settling criterion was not reached within $0\leq t\leq40$.}
\label{tab:delay-sensitivity}
\begin{tabular*}{0.7\textwidth}{@{\extracolsep{\fill}}cccc@{}}
\toprule
$D$ & Peak ratio & $t_{1\%}$ (s) & $m_h$ \\
\midrule
'''+ '\n'.join(lines)+r'''
\bottomrule
\end{tabular*}
\end{table}
'''
    (out/'table3_fragment.tex').write_text(table, encoding='utf-8')


def plot_saved(out, report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'stix', 'font.size': 10,
                         'axes.labelsize': 10, 'axes.titlesize': 10, 'xtick.labelsize': 9,
                         'ytick.labelsize': 9, 'legend.fontsize': 9, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(2, 2, figsize=(7.3, 5.2))
    colors = ['#0072B2', '#009E73', '#E69F00', '#CC3311']
    delays = report['protocol']['delays']
    for delay, color in zip(delays, colors):
        with np.load(out/f'trajectory_D{delay:g}_deeponet_frozen.npz') as a:
            for ax, key in zip(axes.flat[:3], NORM_KEYS):
                ax.semilogy(a['t'], a[key], color=color, lw=1.35, label=rf'$D={delay:g}$')
    for ax, title, ylabel in zip(
        axes.flat[:3],
        ['(a) PDE estimation error', '(b) Delayed-state estimation error', '(c) ODE estimation error'],
        [r'$\|\widetilde{u}(\cdot,t)\|_{H^1}$', r'$\|\widetilde{v}(\cdot,t)\|_{L^2}$', r'$\|\widetilde{X}(t)\|_2$'],
    ):
        ax.set(title=title, xlabel=r'Time $t$', ylabel=ylabel, xlim=(0, T_FINAL))
        ax.grid(True, which='major', alpha=.3, lw=.5)
    ax = axes[1, 1]
    all_margins = [0.]
    for method, color, marker, label in [
        ('traditional', '#444444', 's', 'Numerical gains for each D'),
        ('deeponet_frozen', '#7B3294', 'o', 'Frozen neural profiles'),
    ]:
        margins = [report['cases'][str(delay)]['methods'][method]['decay_margin_per_time'] for delay in delays]
        all_margins.extend(margins)
        ax.plot(delays, margins, color=color, marker=marker, lw=1.4, ms=4, label=label)
    lower, upper = min(all_margins), max(all_margins)
    padding = max(.05, .09*(upper-lower))
    ax.axhline(0, color='black', lw=.7)
    ax.set(title='(d) Discrete numerical decay margin', xlabel=r'Delay $D$',
           ylabel=r'$m_h=-\log\rho(B_D)/\Delta t$', xticks=delays,
           ylim=(lower-padding, upper+padding))
    ax.grid(alpha=.3, lw=.5)
    ax.legend(loc='lower left', fontsize=8, frameon=True, facecolor='white', framealpha=1.)
    fig.legend([Line2D([0], [0], color=c, lw=1.6) for c in colors],
               [rf'$D={delay:g}$' for delay in delays], loc='upper center', ncol=4,
               bbox_to_anchor=(.5, 1.005), frameon=False)
    fig.subplots_adjust(left=.11, right=.98, bottom=.10, top=.89, wspace=.32, hspace=.43)
    fig.savefig(out/'figure2_delay_sensitivity.pdf', bbox_inches='tight')
    fig.savefig(out/'figure2_delay_sensitivity.png', dpi=230, bbox_inches='tight')
    plt.close(fig)
    report['figure_validation'] = {'margin_axis_limits': [lower-padding, upper+padding],
                                   'zero_and_all_negative_margins_included': True,
                                   'trajectory_smoothing_or_clipping': False}
