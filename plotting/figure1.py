"""Figure 1 plotting helpers, including the three error-norm panels."""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, LogLocator, NullLocator

from numerics.error_norms import spatial_error_norms, save_norm_csv

DATA_KEYS = ("uarr", "uhatarr", "varr", "vhatarr", "Xarr", "Xhatarr",
             "karr", "khatarr", "deltaarr", "deltahatarr", "Lvarr",
             "Lvhatarr", "Lwarr", "Lwhatarr", "lambdaarr")


def load_inputs(data_dir=None, archive=None, duration=10.0):
    if archive is not None:
        with np.load(archive, allow_pickle=False) as packed:
            data = {key: packed[key] for key in packed.files}
    else:
        data_dir = Path(data_dir)
        data = {key: np.loadtxt(data_dir/(key+"1.dat")) for key in DATA_KEYS}
        # The upstream notebook saves no coordinate files; its grid is [0,1]
        # and T=10. Distinct names avoid Windows' xarr1/Xarr1 collision.
        data['x'] = (np.loadtxt(data_dir/'spatial_grid1.dat')
                     if (data_dir/'spatial_grid1.dat').exists()
                     else np.linspace(0, 1, data['uarr'].shape[0]))
        data['t'] = (np.loadtxt(data_dir/'time_grid1.dat')
                     if (data_dir/'time_grid1.dat').exists()
                     else np.linspace(0, duration, data['uarr'].shape[1]))
    nx, nt = data['uarr'].shape
    if data['x'].shape != (nx,) or data['t'].shape != (nt,):
        raise ValueError("Coordinates do not agree with trajectory dimensions")
    if np.any(np.diff(data['t']) <= 0):
        raise ValueError("Time coordinates must be increasing")
    for key in ('uarr', 'uhatarr', 'varr', 'vhatarr'):
        if data[key].shape != (nx, nt):
            raise ValueError(key + " must have shape (n_space, n_time)")
    for key in ('Xarr', 'Xhatarr'):
        if data[key].shape != (2, nt):
            raise ValueError(key + " must have shape (2, n_time)")
    if not all(np.all(np.isfinite(a)) for a in data.values()):
        raise ValueError("Input contains non-finite data")
    return data


NORM_SPECS = (("u_H1", r'$\|\tilde{u}(\cdot,t)\|_{H^1}$', 'M'),
              ("v_L2", r'$\|\tilde{v}(\cdot,t)\|_{L^2}$', 'N'),
              ("X_l2", r'$\|\tilde{X}(t)\|_2$', 'O'))


def plot_norm_panel(ax, t, traditional, deeponet, key, label, letter, reference_label='Traditional'):
    """One spatial/Euclidean norm per panel, comparing the two gain designs."""
    for norms, method, color, style in ((traditional, reference_label, '#2855a6', '-'),
                                         (deeponet, 'DeepONet', '#e32836', '--')):
        # Exact zero is left undefined on a log axis, never replaced by a floor.
        values = np.where(norms[key] > 0, norms[key], np.nan)
        ax.semilogy(t, values, linestyle=style, color=color, linewidth=1.5,
                    label=method)
    ax.set_title(f'({letter}) {label}')
    ax.set_xlabel(r'Time $t$')
    ax.set_ylabel('Error norm')
    ax.set_xlim(t[0], t[-1])
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(True, which='major', color='0.85', linewidth=0.6)
    ax.legend(loc='upper right', fontsize=9,
              framealpha=0.94, borderpad=0.35, labelspacing=0.3)


def generate_figures(data, output_dir, reference_label='Traditional'):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    x, t = data['x'], data['t']
    traditional = spatial_error_norms(data['uarr'], data['varr'], data['Xarr'], x)
    deeponet = spatial_error_norms(data['uhatarr'], data['vhatarr'], data['Xhatarr'], x)
    save_norm_csv(output_dir/'error_norms.csv', t, traditional, deeponet)
    summary = {'space_points': len(x), 'time_points': len(t),
               'dx': float(x[1]-x[0]), 'dt': float(t[1]-t[0]),
               'duration': float(t[-1]), 'methods': {}}
    for method, norms in (('traditional', traditional), ('deeponet', deeponet)):
        summary['methods'][method] = {}
        for key in ('u_H1', 'v_L2', 'X_l2', 'energy'):
            a = norms[key]
            summary['methods'][method][key] = {
                'initial': float(a[0]), 'final': float(a[-1]),
                'peak': float(a.max()), 'peak_time': float(t[a.argmax()]),
                'final_over_initial': float(a[-1]/a[0])}
    (output_dir/'norm_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'],
                         'mathtext.fontset': 'cm', 'font.size': 10,
                         'axes.titlesize': 11, 'axes.labelsize': 10,
                         'legend.fontsize': 9, 'xtick.labelsize': 9,
                         'ytick.labelsize': 9, 'pdf.fonttype': 42,
                         'ps.fonttype': 42, 'axes.linewidth': 0.7})
    fig = plt.figure(figsize=(14, 16.5))
    outer = fig.add_gridspec(5, 1, height_ratios=[1.02, 0.96, 1.02, 1.02, 0.87],
                            left=0.055, right=0.945, top=0.977, bottom=0.04, hspace=0.36)
    rows = [outer[i].subgridspec(1, 3, wspace=0.28) for i in range(4)]
    bottom = outer[4].subgridspec(1, 3, wspace=0.28)

    def surface(slot, xx, yy, zz, title, zlabel, xlabel, ylabel):
        ax = fig.add_subplot(slot, projection='3d')
        ax.plot_surface(xx, yy, zz, cmap='coolwarm', alpha=0.93,
                        rcount=65, ccount=65, linewidth=0, rasterized=True)
        ax.set(xlabel=xlabel, ylabel=ylabel, zlabel=zlabel, title=title)
        ax.tick_params(labelsize=8, pad=0)
        ax.xaxis.labelpad = 3
        ax.yaxis.labelpad = 3
        ax.zaxis.labelpad = 3
        ax.view_init(elev=27, azim=-57)
        ax.set_box_aspect((1.0, 1.0, 0.72))
        return ax

    def heatmap(slot, values, extent, title, xlabel, ylabel):
        ax = fig.add_subplot(slot)
        im = ax.imshow(values, extent=extent, aspect='auto', origin='lower',
                       cmap='hot', interpolation='nearest', rasterized=True)
        ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
        cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.035)
        cb.ax.tick_params(labelsize=8)
        return ax

    xx, yy = np.meshgrid(x, x)
    surface(rows[0][0], xx, yy, data['karr'].T, r'(A) $P(\varepsilon,\vartheta)$',
            r'$P(\varepsilon,\vartheta)$', r'$\varepsilon$', r'$\vartheta$')
    surface(rows[0][1], xx, yy, data['khatarr'].T, r'(B) $\hat{P}(\varepsilon,\vartheta)$',
            r'$\hat{P}(\varepsilon,\vartheta)$', r'$\varepsilon$', r'$\vartheta$')
    # Correct upstream panel C: both coordinates are spatial, so x ranges 0..1.
    heatmap(rows[0][2], abs(data['karr']-data['khatarr']).T, [0, 1, 0, 1],
            r'(C) $|P(\varepsilon,\vartheta)-\hat{P}(\varepsilon,\vartheta)|$',
            r'$\varepsilon$', r'$\vartheta$')
    ax = fig.add_subplot(rows[1][0])
    ax.plot(x, data['deltaarr'], color='#2855a6', lw=2, label=r'$\delta$')
    ax.plot(x, data['deltahatarr'], 'r--', lw=1.5, label=r'$\hat{\delta}$')
    ax.set(xlabel=r'$\varepsilon$', ylabel=r'$\delta(\varepsilon)$', title=r'(D) $\delta$ function')
    ax.legend(); ax.grid(alpha=0.3)
    for j, (base, learned, symbol, letter) in enumerate([
            ('Lvarr', 'Lvhatarr', 'v', 'E'), ('Lwarr', 'Lwhatarr', 'w', 'F')], 1):
        ax = fig.add_subplot(rows[1][j])
        for k, colors in enumerate([('#2855a6', '#e32836'), ('#00834b', '#a436a6')]):
            ax.plot(x, data[base][:, k], color=colors[0], lw=2,
                    label=rf'$L_{{{symbol}{k+1}}}$')
            ax.plot(x, data[learned][:, k], '--', color=colors[1], lw=1.5,
                    label=rf'$\hat{{L}}_{{{symbol}{k+1}}}$')
        ax.set(xlabel=r'$\varepsilon$', ylabel=rf'$L_{symbol}(\varepsilon)$',
               title=rf'({letter}) $L_{symbol}$ components')
        ax.legend(); ax.grid(alpha=0.3)

    # Surface display is sampled only for rendering. Norms use all grid points.
    sample = np.unique(np.r_[np.arange(0, len(t), 50), len(t)-1])
    xx, tt = np.meshgrid(x, t[sample])
    for row, symbol, base, learned, letters in [
            (2, 'u', 'uarr', 'uhatarr', 'GHI'), (3, 'v', 'varr', 'vhatarr', 'JKL')]:
        surface(rows[row][0], xx, tt, data[base][:, sample].T,
                rf'({letters[0]}) $\tilde{{{symbol}}}$: {reference_label.lower()} gains',
                rf'$\tilde{{{symbol}}}(\varepsilon,t)$', r'Space $\varepsilon$', 'Time $t$')
        surface(rows[row][1], xx, tt, data[learned][:, sample].T,
                rf'({letters[1]}) $\tilde{{{symbol}}}$: DeepONet gains',
                rf'$\tilde{{{symbol}}}(\varepsilon,t)$', r'Space $\varepsilon$', 'Time $t$')
        heatmap(rows[row][2], abs(data[base]-data[learned]), [t[0], t[-1], 0, 1],
                rf'({letters[2]}) Difference between methods: $\tilde{{{symbol}}}$',
                'Time $t$', r'Space $\varepsilon$')

    for j, (key, label, letter) in enumerate(NORM_SPECS):
        plot_norm_panel(fig.add_subplot(bottom[j]), t, traditional, deeponet, key, label, letter, reference_label)
    fig.savefig(output_dir/'figure1_three_norms.pdf', dpi=350, bbox_inches='tight', pad_inches=0.08)
    fig.savefig(output_dir/'figure1_three_norms.png', dpi=220, bbox_inches='tight', pad_inches=0.08)
    plt.close(fig)

    with plt.rc_context({'font.size': 10, 'axes.titlesize': 12, 'axes.labelsize': 10,
                         'xtick.labelsize': 9, 'ytick.labelsize': 9}):
        fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.4), constrained_layout=True)
        for ax, (key, label, letter) in zip(axes, NORM_SPECS):
            plot_norm_panel(ax, t, traditional, deeponet, key, label, letter, reference_label)
        fig.savefig(output_dir/'error_norms_three_panels.pdf')
        fig.savefig(output_dir/'error_norms_three_panels.png', dpi=300)
        plt.close(fig)
    print(json.dumps(summary, indent=2))
    return summary
