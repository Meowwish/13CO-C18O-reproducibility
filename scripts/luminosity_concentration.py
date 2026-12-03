"""Concentration of estimated line luminosity among sampled particles.

For the whole 30 kpc field and the five-state common domain: share of the
estimated 13CO and C18O luminosity carried by the 1, 10 and 50 largest
contributions, and the effective number of particles (sum y)^2 / sum y^2,
with y_i = luminosity per H x nuclei / pi x geometric weight.
Direct probability samples only; no independent-test data.
"""
import argparse
import json
import os
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent
BRANCHES = ('Full', 'Source_removed', 'Actual_exchange_off', 'Uniform_exchange_on', 'Uniform_exchange_off')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workflow', default=str(ROOT.parent))
    parser.add_argument('--output', default=str(ROOT / 'results.json'))
    args = parser.parse_args()
    if os.uname().nodename.startswith('gadi-'):
        assert os.environ.get('PBS_JOBID'), 'run under PBS on Gadi'
    sigma = Path(args.workflow) / 'sigmaNT_fullparent_20261124'
    with np.load(sigma / 'population_sigma.npz') as f:
        values, good = f['values'][:, 1], f['qualified'][:, 1]     # sigma_NT = 2 km/s
    out = dict(definition=__doc__.strip(), rows=[])
    with h5py.File(sigma / 'sample.h5', 'r') as h:
        for cohort, offset in (('global', 0), ('outer', 2048)):
            g = h[cohort]
            w = g['nuclei'][:] / g['pi'][:] * g['kernel'][:, 1, 18]   # zero-padded operator, full field
            sl = slice(offset, offset + 2048)
            common = good[sl].all(axis=1)
            for b, branch in enumerate(BRANCHES):
                for line, name in ((7, '13CO'), (8, 'C18O')):
                    y = np.sort(np.where(common, values[sl, b, line], 0.) * w)[::-1]
                    total = y.sum()
                    out['rows'].append(dict(cohort=cohort, state=branch, line=name, common_particles=int(common.sum()),
                                            top1_share=float(y[0] / total), top10_share=float(y[:10].sum() / total),
                                            top50_share=float(y[:50].sum() / total),
                                            effective_particles=float(total**2 / (y**2).sum())))
    Path(args.output).write_text(json.dumps(out, indent=1, allow_nan=False) + '\n')
    for r in out['rows']:
        if r['state'] in ('Full', 'Uniform_exchange_off'):
            print(r['cohort'], r['state'], r['line'], round(r['top50_share'], 3), round(r['effective_particles']))


if __name__ == '__main__':
    main()
