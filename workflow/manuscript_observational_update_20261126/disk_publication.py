"""Matched aperture means, conditional noise and explicit window sensitivity."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
STYLES = {'no_clump_sigma2': ('.5', 'No clumping'),
          'clump_sigma1': ('#2166ac', 'Clumping; 1 km/s'),
          'clump_sigma2': ('#1b7837', 'Clumping; 2 km/s'),
          'clump_sigma4': ('#b2182b', 'Clumping; 4 km/s')}


def draw(observed, models):
    regions = [[.5, 6.], [1., 6.], [2., 6.], [3., 6.], [4., 6.]]
    reference = [next(r for r in observed if r['declared_reference'] and r['region_kpc'] == region) for region in regions]
    x = np.array([r[0] for r in regions])
    plt.rcParams.update({'font.size': 10, 'axes.labelsize': 10, 'axes.titlesize': 11,
                        'xtick.labelsize': 9, 'ytick.labelsize': 9})
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.6), constrained_layout=True)
    for line, ax in enumerate(axes[0]):
        for j, row in enumerate(reference):
            y = row['mean_W'][line]
            err = 1.96*row['noise_by_block_length']['4']['line_standard_errors'][line]
            ax.errorbar(x[j], y, yerr=err, color='k', marker='s', mfc='none' if x[j] < 2 else 'k',
                        capsize=3, label='Aligned; conditional noise 95%' if j == 2 else None)
        for model, (color, label) in STYLES.items():
            for angle in (0., 90.):
                rows = [next(r for r in models if r['model'] == model and r['rotation_deg'] == angle and r['region_kpc'] == region) for region in regions]
                ax.plot(x, [r['mean_W_CO12_CO13_C18O'][line]['point'] for r in rows], color=color,
                        marker='o', ms=3, linestyle='-' if angle == 0 else ':', label=label if angle == 0 else None)
        ax.set(title=(r'$^{12}$CO(1–0)', r'$^{13}$CO(1–0)', r'C$^{18}$O(1–0)')[line], ylabel=r'Mean $W$ [K km s$^{-1}$]')
        ax.set_yscale('log')
    for ax, key, title in zip(axes[1, :2], ['CO12_to_13', 'CO13_to_18'], [r'$W_{12}/W_{13}$', r'$W_{13}/W_{18}$']):
        for j, row in enumerate(reference):
            result = row['noise_by_block_length']['4']['ratios'][key]
            assert result['bounded']
            y = result['point']
            lo, hi = result['interval_95']
            ax.errorbar(x[j], y, yerr=[[y-lo], [hi-y]], color='k', marker='s',
                        mfc='none' if x[j] < 2 else 'k', capsize=3)
        sensitivity = []
        for region in regions:
            choices = [r['noise_by_block_length']['4']['ratios'][key]['point'] for r in observed
                       if r['region_kpc'] == region and r['baseline_degree'] == 1
                       and r['integrated_channel_width_km_s'] in (60., 100., 164.)]
            sensitivity.append([min(choices), max(choices)])
        bounds = np.array(sensitivity)
        ax.fill_between(x, bounds[:, 0], bounds[:, 1], color='0.5', alpha=.16,
                        label='60–164 km/s range')
        for model, (color, _) in STYLES.items():
            for angle in (0., 90.):
                rows = [next(r for r in models if r['model'] == model and r['rotation_deg'] == angle and r['region_kpc'] == region) for region in regions]
                ax.plot(x, [10**r['log_ratios'][key]['point'] for r in rows], color=color,
                        marker='o', ms=3, linestyle='-' if angle == 0 else ':')
                if model == 'clump_sigma2' and angle == 0:
                    limits = np.array([r['log_ratios'][key]['interval_95'] for r in rows])
                    ax.fill_between(x, 10**limits[:, 0], 10**limits[:, 1], color=color, alpha=.12)
        ax.set(title=title, ylabel='Ratio of aperture mean intensities')
    gas_path = Path(__file__).resolve().parent.parent/'observational_bridge_unitfix_20261125/model_gas_decomposition.json'
    gas = json.loads(gas_path.read_text())['rows']
    for model, (color, _) in STYLES.items():
        for angle in (0., 90.):
            rows = [next(r for r in gas if r['model'] == model and r['rotation_deg'] == angle and r['region_kpc'] == region) for region in regions]
            axes[1, 2].plot(x, [r['alpha_CO_with_model_He'] for r in rows], color=color,
                            marker='o', ms=3, linestyle='-' if angle == 0 else ':')
    axes[1, 2].set(title='Model molecular mass / CO emission',
                   ylabel=r'$\alpha_{\rm CO}$ [M$_\odot$ pc$^{-2}$ / (K km s$^{-1}$)]')
    axes[1, 2].text(.05, .96, 'Model component with known chemistry\nHe included; no observed mass estimate',
                    transform=axes[1, 2].transAxes, ha='left', va='top', fontsize=8)
    for ax in axes.ravel():
        ax.axvline(2., color='k', ls='--', lw=.7, alpha=.4)
        ax.set_xlabel('Inner radius [kpc]')
        ax.grid(alpha=.17)
    axes[0, 0].text(2.04, .98, 'Primary aperture', transform=axes[0, 0].get_xaxis_transform(),
                    ha='left', va='top', fontsize=8)
    axes[0, 0].legend(fontsize=7.7, loc='lower left')
    axes[1, 1].legend(fontsize=8)
    for extension in ('png', 'pdf'):
        fig.savefig(ROOT/f'disk_inner_boundary.{extension}', dpi=180)
    plt.close(fig)
