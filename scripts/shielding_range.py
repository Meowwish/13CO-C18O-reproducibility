"""Share of sampled gas whose 12C/13C lies inside the tabulated shielding range.

The CO shielding tables exist for 12C/13C = 35 and 69 and assume 16O/18O = 557.
For each sample and composition this gives the design-weighted fraction of
hydrogen nuclei (weight nuclei/pi, all 2,048 sampled particles) with 12C/13C
below 35, within 35-69 and above 69, and weighted quantiles of 16O/18O.
Gas-weighted, not emission-weighted. Direct probability samples only.
"""
import argparse
import json
import os
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent


def wq(x, w, q):
    o = np.argsort(x)
    c = np.cumsum(w[o]) / w.sum()
    return float(x[o][np.searchsorted(c, q)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workflow', default=str(ROOT.parent))
    parser.add_argument('--output', default=str(ROOT / 'results.json'))
    args = parser.parse_args()
    if os.uname().nodename.startswith('gadi-'):
        assert os.environ.get('PBS_JOBID'), 'run under PBS on Gadi'
    out = dict(definition=__doc__.strip(), rows=[])
    with h5py.File(Path(args.workflow) / 'sigmaNT_fullparent_20261124/sample.h5', 'r') as h:
        for cohort in ('global', 'outer'):
            g = h[cohort]
            w = g['nuclei'][:] / g['pi'][:]
            for name, key in (('Full', 'actual'), ('Source_removed', 'slug'), ('Uniform', 'uniform')):
                raw = g[key][:]          # n_H, N_H, dV/dr, x12C, x13C, x16O, x18O
                ok = (raw[:, 4] > 0) & (raw[:, 6] > 0)
                c, o = raw[ok, 3] / raw[ok, 4], raw[ok, 5] / raw[ok, 6]
                ww = w[ok]
                out['rows'].append(dict(
                    cohort=cohort, composition=name, particles=int(ok.sum()),
                    weight_share_without_rare_isotope=float(w[~ok].sum() / w.sum()),
                    C_ratio_below_35=float(ww[c < 35].sum() / ww.sum()),
                    C_ratio_35_to_69=float(ww[(c >= 35) & (c <= 69)].sum() / ww.sum()),
                    C_ratio_above_69=float(ww[c > 69].sum() / ww.sum()),
                    C_ratio_quantiles_5_50_95=[wq(c, ww, q) for q in (.05, .5, .95)],
                    O_ratio_quantiles_5_50_95=[wq(o, ww, q) for q in (.05, .5, .95)],
                    O_ratio_above_557=float(ww[o > 557].sum() / ww.sum())))
    Path(args.output).write_text(json.dumps(out, indent=1, allow_nan=False) + '\n')
    for r in out['rows']:
        print(r['cohort'], r['composition'], round(r['C_ratio_below_35'], 3), round(r['C_ratio_35_to_69'], 3),
              round(r['C_ratio_above_69'], 3), [round(x, 1) for x in r['O_ratio_quantiles_5_50_95']], round(r['O_ratio_above_557'], 3))


if __name__ == '__main__':
    main()
