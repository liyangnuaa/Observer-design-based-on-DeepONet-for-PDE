"""Refresh figures for the trainable-trunk cascade without editing manuscripts.

Examples (run only after new checkpoints are ready):
  python trunk/refresh_outputs.py figure1
  python trunk/refresh_outputs.py delay
  python trunk/refresh_outputs.py all
  python trunk/refresh_outputs.py all --plot-only

Model interface: trunk.inference.TrunkCascade(directory), model.x, and
model(lambda_samples) -> x, P, delta, Lw, Lv, Lw_epsilon. Only the new model is
used. No comparison with old-model trajectories is imposed. Numerical work
and generated files are confined to output/trunk_refresh/figure1 and /delay.
"""
from __future__ import annotations

import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import argparse
import csv
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from numerics import delay_experiment as delay_helpers
from numerics.reference import coefficient, solve_reference
from numerics.errors import norm_triangle, norm_1d, residual, validate
from numerics.error_norms import spatial_error_norms
from plotting.figure1 import generate_figures, load_inputs
from numerics.gains import GainProblem, assemble_gains
from numerics.dynamics import ErrorDynamics

OUTPUT = ROOT/'output/trunk_refresh'
DELAYS = (0.5, 1.0, 2.0, 3.0)


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def file_info(path):
    path = Path(path)
    return {'bytes': path.stat().st_size,
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def model_snapshot(directory):
    paths = sorted(p for p in Path(directory).iterdir()
                   if p.is_file() and p.suffix.lower() in ('.pt', '.pth', '.npz', '.json'))
    if not any(p.suffix.lower() in ('.pt', '.pth') for p in paths):
        raise FileNotFoundError(f'No trained checkpoints found in {directory}')
    return {p.name: file_info(p) for p in paths}


def verify_snapshot(directory, before):
    after = {name: file_info(Path(directory)/name) for name in before}
    if after != before:
        raise RuntimeError('Model-directory inputs changed while figures were being generated; rerun after training/evaluation ends.')


def source_manifest():
    paths = list((ROOT/'trunk').glob('*.py')) + [
        ROOT/'numerics/reference.py', ROOT/'numerics/delay_experiment.py',
        ROOT/'numerics/dynamics.py', ROOT/'numerics/gains.py',
        ROOT/'plotting/figure1.py', ROOT/'numerics/error_norms.py',
        ROOT/'numerics/errors.py']
    return {str(p.relative_to(ROOT)): file_info(p) for p in paths if p.is_file()}


def canonical_profiles(raw):
    """Check physical values and canonicalize exterior P entries for storage."""
    result = {key: np.asarray(raw[key], dtype=float).copy()
              for key in ('x', 'P', 'delta', 'Lw', 'Lv')}
    np.testing.assert_allclose(result['x'], np.linspace(0, 1, 201), atol=1e-14, rtol=0)
    assert result['P'].shape == (201, 201)
    assert result['delta'].shape == (201,)
    assert result['Lw'].shape == result['Lv'].shape == (201, 2)
    mask = np.tri(201, dtype=bool)
    assert np.all(np.isfinite(result['P'][mask]))
    result['P'][~mask] = 0.0  # storage only; never a physical outside-domain value
    if 'Lw_epsilon' in raw:
        result['Lw_epsilon'] = np.asarray(raw['Lw_epsilon'], dtype=float).copy()
        assert result['Lw_epsilon'].shape == (201, 2)
    assert all(np.all(np.isfinite(a)) for a in result.values())
    return result


def load_model(directory):
    import torch
    from trunk.inference import TrunkCascade
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float64)
    model = TrunkCascade(directory)
    np.testing.assert_allclose(model.x, np.linspace(0, 1, 201), rtol=0, atol=1e-14)
    return model


def profile_errors(reference, learned):
    x = reference['x']
    answer = {'P': norm_triangle(reference['P']-learned['P'], x),
              'delta': norm_1d(reference['delta']-learned['delta'], x),
              'Lw': norm_1d(reference['Lw']-learned['Lw'], x),
              'residual': residual(learned['P'], learned['Lw'], learned['Lv'], .005, .02)}
    if 'Lw_epsilon' in learned:
        answer['analytic_boundary_residual'] = float(np.linalg.norm(
            .02*learned['Lv'][0]-learned['P'][0, 0]*learned['Lw'][0]+learned['Lw_epsilon'][0]))
    return answer


def plot_figure1(out):
    data = load_inputs(archive=out/'figure1_inputs.npz')
    plotted = dict(data)
    mask = np.tri(len(data['x']), dtype=bool)
    for key in ('karr', 'khatarr'):
        plotted[key] = np.where(mask, data[key], np.nan)
        assert np.isnan(plotted[key][~mask]).all()
        assert np.isfinite(data[key]).all()
    summary=generate_figures(plotted, out, reference_label='Reference')
    for ext in ('pdf','png'):
        shutil.copy2(out/('figure1_three_norms.'+ext),out/('figure1.'+ext))
    return summary


def refresh_figure1(model, directory, snapshot, frozen):
    out = OUTPUT/'figure1'
    out.mkdir(parents=True, exist_ok=True)
    print('Figure 1: computing corrected D=1 reference', flush=True)
    raw_reference = solve_reference(5., n=200, refinement=8, delay=1.)
    reference = canonical_profiles(raw_reference)
    np.savez_compressed(out/'reference_D1.npz',
                        **{k: v for k, v in raw_reference.items() if isinstance(v, np.ndarray)})
    np.savez_compressed(out/'prediction_D1.npz', **frozen)
    problem = GainProblem(gamma=5., delay=1.)
    np.testing.assert_array_equal(problem.px, [7.3247, -3.5530])
    trajectories, assembled, stability = {}, {}, {}
    for name, profiles in [('reference', reference), ('deeponet', frozen)]:
        print(f'Figure 1: simulating {name}, T=10, dt=0.001', flush=True)
        pa, pb = assemble_gains(profiles['P'], profiles['Lw'], profiles['Lv'], problem)
        system = ErrorDynamics(1., pa, pb, problem.px, dt=.001, intervals=200)
        t, u, v, X = system.trajectory(T=10., sample_dt=.001)
        assert len(t) == 10001
        trajectories[name] = (t, u, v, X)
        assembled[name+'_pa'], assembled[name+'_pb'] = pa, pb
        stability[name] = system.numerical_margin()
    t, u, v, X = trajectories['reference']
    tn, un, vn, Xn = trajectories['deeponet']
    np.testing.assert_array_equal(tn, t)
    data = {'x': problem.x, 't': t, 'uarr': u, 'varr': v, 'Xarr': X,
            'uhatarr': un, 'vhatarr': vn, 'Xhatarr': Xn,
            'karr': reference['P'], 'khatarr': frozen['P'],
            'deltaarr': reference['delta'], 'deltahatarr': frozen['delta'],
            'Lwarr': reference['Lw'], 'Lwhatarr': frozen['Lw'],
            'Lvarr': reference['Lv'], 'Lvhatarr': frozen['Lv'],
            'lambdaarr': coefficient(problem.x, 5.), 'kernel_domain_mask': np.tri(201, dtype=bool)}
    assert all(np.all(np.isfinite(a)) for a in data.values())
    verify_snapshot(directory, snapshot)
    np.savez_compressed(out/'figure1_inputs.npz', **data)
    np.savez_compressed(out/'assembled_gains.npz', x=problem.x, px=problem.px, **assembled)
    errors = profile_errors(reference, frozen)
    save_json(out/'kernel_errors.json', errors)
    summary = plot_figure1(out)
    report = {'case': {'D': 1., 'Gamma': 5., 'T': 10., 'dt': .001, 'dx': .005,
                       'sample_dt': .001, 'px': problem.px.tolist()},
              'model_directory': str(Path(directory).resolve()), 'model_inputs': snapshot,
              'source_files': source_manifest(), 'reference_metadata': raw_reference['metadata'],
              'reference_shooting': raw_reference['shooting'],
              'data_semantics': 'Both sets of trajectories are observer-error states; hatted archive names denote learned gains, not plant state estimates.',
              'kernel_display': 'P exterior values are storage zeros; only plotting copies use NaNs outside the physical triangle. No norm or trajectory is masked.',
              'figure_layout': '5x3; final panels M u_H1, N v_L2, O X_l2; spatial symbols epsilon/vartheta.',
              'kernel_errors': errors, 'norm_summary': summary,
              'discrete_margins': stability,
              'margin_note': 'Discrete-system diagnostic, not a certified PDE stability margin.',
              'validation': validate(),
              'old_model_trajectory_comparison': 'Not applicable: this run uses the new trainable-trunk model.',
              'visual_validation': 'Pending visual PDF/PNG inspection after execution.'}
    save_json(out/'refresh_summary.json', report)
    print('Figure 1 complete: '+str(out), flush=True)


def refresh_delay(model, directory, snapshot, frozen):
    out = OUTPUT/'delay'
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    np.savez_compressed(out/'frozen_D1_profiles.npz', **frozen)
    report = {'protocol': {
        'delays': list(DELAYS), 'Gamma': 5., 'T': 40., 'dt': .001, 'dx': .005, 'sample_dt': .01,
        'neural_policy': 'Freeze the new trainable-trunk D=1 P, delta and Lw profiles. Update analytic Lv for each known D; no cross-delay retraining.',
        'numerical_policy': 'Corrected solve_reference(gamma=5,n=200,refinement=8,delay=D): characteristic Goursat, Volterra quadrature, DOP853/least_squares iterative shooting.',
        'px_policy': 'For each D, use reference Lv(0) to place ODE poles at -1.5,-1.0; share px between reference and neural cases.',
        'gain_assembly': 'assemble_gains, independently checked by rowwise trapezoidal quadrature on [0,x_i].',
        'dynamics': 'ErrorDynamics, float64 semi-implicit update and upwind transport, same initial conditions in both methods.',
        'settling_definition': 'First sampled time after the final value exceeding 1% of the initial combined norm, if reached within [0,40]; otherwise null.',
        'margin_definition': '-log(rho(B_D))/dt of the implemented discrete system, not a certified PDE stability margin.',
        'refinement': 'D=3: halve dt to .0005; then halve dx to .0025 at dt=.0005, linearly interpolating the same assembled pa,pb. No gain reconstruction at the refined dynamics grid.',
        'internal_method_key_note': "The helper key 'traditional' denotes the corrected numerical reference, not the historical Adam/Euler result."},
        'model_directory': str(Path(directory).resolve()), 'model_inputs': snapshot,
        'cases': {}, 'validation': {}, 'source_files': source_manifest()}
    save_json(out/'sensitivity_results.json', report)
    with (out/'norms_vs_delay.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['D', 'method', 'time', 'u_H1', 'v_L2', 'X_l2', 'combined_norm_relative_to_initial'])
        for D in DELAYS:
            print(f'Delay sensitivity: numerical reference D={D:g}', flush=True)
            reference = solve_reference(5., n=200, refinement=8, delay=D)
            np.savez_compressed(out/f'reference_D{D:g}.npz',
                                **{k: v for k, v in reference.items() if isinstance(v, np.ndarray)})
            save_json(out/f'reference_D{D:g}_metadata.json',
                      {'metadata': reference['metadata'], 'shooting': reference['shooting']})
            gains, px, poles, Lvhat, checks = delay_helpers.construct_gains(D, reference, frozen)
            np.savez_compressed(out/f'gains_D{D:g}.npz', x=frozen['x'], px=px, Lvhat=Lvhat,
                                pa_reference=gains['traditional'][0], pb_reference=gains['traditional'][1],
                                pa_frozen=gains['deeponet_frozen'][0], pb_frozen=gains['deeponet_frozen'][1])
            case = {'px': px.tolist(), 'placed_reference_ode_poles': poles.tolist(),
                    'frozen_Lw_relative_L2_error': float(np.linalg.norm(frozen['Lw']-reference['Lw'])/np.linalg.norm(reference['Lw'])),
                    'frozen_Lw_max_abs_error': float(np.max(abs(frozen['Lw']-reference['Lw']))),
                    'quadrature_checks': checks, 'methods': {}}
            report['cases'][str(D)] = case
            for method in delay_helpers.METHODS:
                print(f'Delay sensitivity: D={D:g} {method}', flush=True)
                pa, pb = gains[method]
                x, t, u, v, X, norms, metrics, relative = delay_helpers.simulate(D, pa, pb, px)
                case['methods'][method] = metrics
                np.savez_compressed(out/f'trajectory_D{D:g}_{method}.npz',
                                    t=t, x=x, u=u, v=v, X=X, combined_norm_relative=relative, **norms)
                for i, ti in enumerate(t):
                    writer.writerow([D, method, ti, *(norms[k][i] for k in delay_helpers.NORM_KEYS), relative[i]])
                stream.flush()
                save_json(out/'sensitivity_results.json', report)
                if D == 3.:
                    print(f'D=3 half-time-step check: {method}', flush=True)
                    xr, tr, ur, vr, Xr, nr, mr, rr = delay_helpers.simulate(D, pa, pb, px, dt=.0005)
                    np.testing.assert_array_equal(tr, t)
                    dt_change = delay_helpers.relative_curve_changes(norms, nr)
                    report['validation'][method+'_D3_half_dt_relative_curve_change'] = dt_change
                    report['validation'][method+'_D3_half_dt_metrics'] = mr
                    report['validation'][method+'_D3_half_dt_below_3percent'] = max(dt_change.values()) < .03
                    np.savez_compressed(out/f'refinement_D3_{method}_half_dt.npz',
                                        t=tr, x=xr, combined_norm_relative=rr, **nr)
                    print(f'D=3 half-space-step check: {method}', flush=True)
                    xf, tf, uf, vf, Xf, nf, mf, rf = delay_helpers.simulate(D, pa, pb, px, dt=.0005, intervals=400)
                    np.testing.assert_array_equal(tf, tr)
                    dx_change = delay_helpers.relative_curve_changes(nr, nf)
                    report['validation'][method+'_D3_half_dx_relative_curve_change'] = dx_change
                    report['validation'][method+'_D3_half_dx_metrics'] = mf
                    report['validation'][method+'_D3_half_dx_below_15percent'] = max(dx_change.values()) < .15
                    np.savez_compressed(out/f'refinement_D3_{method}_half_dx.npz',
                                        t=tf, x=xf, combined_norm_relative=rf, **nf)
                    save_json(out/'sensitivity_results.json', report)
    verify_snapshot(directory, snapshot)
    report['validation']['model_inputs_unchanged'] = True
    report['validation']['all_tested_frozen_cases_have_positive_discrete_margin'] = all(
        report['cases'][str(D)]['methods']['deeponet_frozen']['positive_discrete_margin'] for D in DELAYS)
    report['elapsed_seconds'] = time.perf_counter()-start
    delay_helpers.write_table(out, report)
    delay_helpers.plot_saved(out, report)
    report['visual_validation'] = 'Pending visual PDF/PNG inspection after execution.'
    save_json(out/'sensitivity_results.json', report)
    print('Figure 2 / Table 3 complete: '+str(out), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('figure1', 'delay', 'all'))
    parser.add_argument('--model-dir', type=Path, default=ROOT/'output/trunk_D1')
    parser.add_argument('--plot-only', action='store_true', help='Replot this script\'s saved results; no inference or simulation')
    args = parser.parse_args()
    if args.plot_only:
        if args.command in ('figure1', 'all'):
            plot_figure1(OUTPUT/'figure1')
        if args.command in ('delay', 'all'):
            out = OUTPUT/'delay'
            report = json.loads((out/'sensitivity_results.json').read_text(encoding='utf-8'))
            delay_helpers.write_table(out, report)
            delay_helpers.plot_saved(out, report)
            save_json(out/'sensitivity_results.json', report)
        return
    snapshot = model_snapshot(args.model_dir)
    model = load_model(args.model_dir)
    frozen = canonical_profiles(model(coefficient(model.x, 5.)))
    if 'Lw_epsilon' not in frozen:
        raise ValueError('TrunkCascade must return Lw_epsilon for the boundary residual check')
    if args.command in ('figure1', 'all'):
        refresh_figure1(model, args.model_dir, snapshot, frozen)
    if args.command in ('delay', 'all'):
        refresh_delay(model, args.model_dir, snapshot, frozen)


if __name__ == '__main__':
    main()
