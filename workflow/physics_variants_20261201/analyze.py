"""Matched annular ratios for the physics variants, paired with the fiducial."""
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent
ISO = ROOT.parent
sys.path.insert(0, str(ISO / 'radial_matched_20261201'))
import radial  # noqa: E402  (annulus combinations, constants, stratified variance)

assert int(os.environ.get('PBS_NCPUS', '0')) > 0
VARIANTS = ('rad', 'dust', 'rad_dust')
gate = json.loads((radial.GATE_JSON).read_text())['rows']
counts = [r['original_pixels'] for r in gate]
mix = radial.combos(counts)
with h5py.File(radial.SIGMA / 'sample.h5', 'r') as f:
    g = f['global']
    nuclei, pi, strata, population = [g[k][:] for k in ('nuclei', 'pi', 'stratum', 'population')]
with np.load(radial.DISK / 'geometry.npz') as geo:
    kernel = geo['kernel'][:, 0, :]
with np.load(radial.SIGMA / 'population_sigma.npz') as f:
    fid, fid_good = f['values'][:2048, 1, 0].copy(), f['qualified'][:2048, 1, 0].copy()
v = np.load(ROOT / 'variants.npz')
review = json.loads((ROOT / 'review.json').read_text())
base = nuclei / pi
name = lambda key: f'{key[0]:g}-{key[1]:g}'
out = dict(review=review, definition='Same annular operator as radial_matched_20261201. Each variant is compared with the '
           'fiducial on the draws qualified in both (zero weight draws outside the aperture were never solved and '
           'contribute nothing to either). Nominal first-stage sampling errors; unknown light excluded.', variants={})
for k, label in enumerate(VARIANTS):
    attempted = v['attempted'][:, k]
    mask = fid_good & v['qualified'][:, k]
    lost = attempted & fid_good & ~v['qualified'][:, k]
    rows, scores = {}, {}
    for key in radial.COARSE:
        kk = kernel @ mix[key]
        res = {}
        for tag, values in (('fiducial', fid), ('variant', v['values'][:, k])):
            part = (base * kk)[:, None] * np.where(mask[:, None], values[:, 6:9], 0.) * radial.CONVERSION
            total = part.sum(axis=0)
            assert (total > 0).all()
            s = (part[:, 1] / total[1] - part[:, 2] / total[2]) / np.log(10)
            scores[(key, tag)] = s
            res[tag] = dict(mean_W=total.tolist(), R13_18=float(total[1] / total[2]), R12_13=float(total[0] / total[1]),
                            log_R13_18_sampling_se=radial.stratified_se(s, strata, population))
        d = scores[(key, 'variant')] - scores[(key, 'fiducial')]
        res['delta_log_R13_18_variant_minus_fiducial'] = dict(
            point=float(np.log10(res['variant']['R13_18'] / res['fiducial']['R13_18'])),
            sampling_se=radial.stratified_se(d, strata, population))
        res['W12_variant_over_fiducial'] = res['variant']['mean_W'][0] / res['fiducial']['mean_W'][0]
        rows[name(key)] = res
    contrast = {}
    for tag in ('fiducial', 'variant'):
        s = scores[((4., 6.), tag)] - scores[((.5, 2.), tag)]
        contrast[tag] = dict(delta_log_R13_18=float(np.log10(rows['4-6'][tag]['R13_18'] / rows['0.5-2'][tag]['R13_18'])),
                             sampling_se=radial.stratified_se(s, strata, population))
    s = (scores[((4., 6.), 'variant')] - scores[((.5, 2.), 'variant')]) - (scores[((4., 6.), 'fiducial')] - scores[((.5, 2.), 'fiducial')])
    contrast['variant_minus_fiducial'] = dict(point=contrast['variant']['delta_log_R13_18'] - contrast['fiducial']['delta_log_R13_18'],
                                              sampling_se=radial.stratified_se(s, strata, population))
    gas = base * kernel[:, 0]
    out['variants'][label] = dict(common_draws=int(mask.sum()), fiducial_qualified_but_variant_unqualified=int(lost.sum()),
                                  aperture_gas_weight_lost_fraction=float(gas[lost].sum() / gas[attempted].sum()),
                                  annuli=rows, contrast_4_6_minus_0p5_2=contrast)
(ROOT / 'annular_variants.json').write_text(json.dumps(out, indent=1, allow_nan=False) + '\n')
for label, r in out['variants'].items():
    c = r['contrast_4_6_minus_0p5_2']
    print(label, r['common_draws'], {a: round(x['variant']['R13_18'], 2) for a, x in r['annuli'].items()},
          'contrast fid %.3f var %.3f diff %.3f +- %.3f' % (c['fiducial']['delta_log_R13_18'], c['variant']['delta_log_R13_18'],
                                                          c['variant_minus_fiducial']['point'], c['variant_minus_fiducial']['sampling_se']))
