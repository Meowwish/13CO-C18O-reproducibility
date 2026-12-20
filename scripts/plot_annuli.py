"""Figure: matched-beam annular 13CO/C18O and 12CO/13CO, M51 versus model."""
import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
ANNULI = ('0.5-2', '2-4', '4-6')
X = np.array([1.25, 3., 5.])
STYLES = {'no_clump_sigma2': ('0.5', 'No clumping'), 'clump_sigma1': ('#2166ac', 'Clumping; 1 km/s'),
          'clump_sigma2': ('#1b7837', 'Clumping; 2 km/s'), 'clump_sigma4': ('#b2182b', 'Clumping; 4 km/s')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT / 'results.json')
    parser.add_argument('--output', type=Path, default=ROOT)
    args = parser.parse_args()
    if os.uname().nodename.startswith('gadi-'):
        assert os.environ.get('PBS_JOBID'), 'plot under PBS on Gadi'
    d = json.loads(args.results.read_text())
    moments=json.loads(args.results.with_name('extraction.json').read_text())['regions']
    plt.rcParams.update({'font.size': 10, 'axes.labelsize': 10, 'axes.titlesize': 11, 'legend.fontsize': 8})
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.0), constrained_layout=True)
    for ax, key, se_key, title in ((axes[0], 'R13_18', 'log_R13_18_sampling_se', r'$W_{13}/W_{18}$'),
                                   (axes[1], 'R12_13', 'log_R12_13_sampling_se', r'$W_{12}/W_{13}$')):
        for model, (color, label) in STYLES.items():
            rows = [d['model'][model][a] for a in ANNULI]
            y = np.array([r[key] for r in rows])
            ax.plot(X, y, color=color, marker='o', ms=3, label=label)
            if model == 'clump_sigma2':
                se = np.array([r[se_key] for r in rows])
                ax.fill_between(X, y * 10**(-1.96 * se), y * 10**(1.96 * se), color=color, alpha=.12)
        window = np.array([[d['observed'][a][w][key]['point'] for w in ('60', '100', '164')] for a in ANNULI])
        ax.fill_between(X, window.min(axis=1), window.max(axis=1), color='0.5', alpha=.16, label='60–164 km/s range')
        for j, a in enumerate(ANNULI):
            r = d['observed'][a]['100'][key]
            assert r['bounded']
            lo, hi = r['interval_95']
            ax.errorbar(X[j], r['point'], yerr=[[r['point'] - lo], [hi - r['point']]], color='k', marker='s', capsize=3,
                        label='M51 aligned (noise 95%)' if j == 0 else None)
        if key=='R13_18':
            ax.plot(X, [moments[k]['moments_R'] for k in ANNULI], ls='none',marker='D',
                    ms=7,mfc='none',mec='#743897',mew=1.5,zorder=6,label='M51 CLAWS moments')
        ax.set(title=title, xlabel='Annulus [kpc]', ylabel='Ratio of annular mean intensities', xticks=X,
               xticklabels=['0.5–2', '2–4', '4–6'], xlim=(.5, 5.75))
        ax.grid(alpha=.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=3, frameon=False)
    for extension in ('png', 'pdf'):
        fig.savefig(args.output / f'annuli.{extension}', dpi=180)
    print('figure written')


if __name__ == '__main__':
    main()
