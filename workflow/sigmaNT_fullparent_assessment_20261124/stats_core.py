"""Independent total/Jacobian/FPC replay,adapted only for the two-branch study."""
import json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent
ISO = ROOT.parent
SOURCE = ISO / 'sigmaNT_fullparent_20261124'
SIGMA = (1.,2.,4.)
BRANCHES = ('actual_on','slug_on','actual_off','uniform_on','uniform_off')
REGIONS = tuple([f'annulus_{i}_{i+1}' for i in range(15)] + ['inner_1_8','outer_8_15','disc_0_15','full_field'])
EFFECTS = dict(source=(1,0),exchange=(0,2),uniform_exchange=(3,4),pattern_on=(0,3),pattern_off=(2,4))
OFFSET = 3 * np.log10(109782173400 / 110201354300)

class Survey:
    def __init__(self, group, values):
        self.values = values
        self.n = len(values)
        self.w = group['nuclei'][:] / group['pi'][:]
        self.mass = group['mass'][:] / group['pi'][:]
        self.spatial = group['kernel'][:]
        self.sfr = group['sfr_kernel'][:]
        self.strata = group['stratum'][:]
        self.population = group['population'][:]
        self.available = np.bincount(self.strata, minlength=len(self.population))
        self.cache = {}

    def contributions(self, score, population=None):
        population = self.population if population is None else population
        result = {}
        for h in np.unique(self.strata):
            x = np.asarray(score)[self.strata == h]
            m, N = len(x), int(population[h])
            assert 0 < m <= N
            if m < N:
                assert m >= 2
                result[int(h)] = float(m * (1 - m / N) / (m - 1) * np.sum((x - x.mean())**2))
            else:
                result[int(h)] = 0.
        return result

    def interval(self, point, score, population=None):
        if not np.isfinite(point) or not np.isfinite(score).all():
            return dict(point=None, standard_error=None, interval_95=None)
        se = float(np.sqrt(sum(self.contributions(score, population).values())))
        return dict(point=float(point), standard_error=se, interval_95=[float(point - 1.96 * se), float(point + 1.96 * se)])

    def bundle(self, model, branch, mask, kernel='spatial', op=None):
        op = (0 if branch < 2 else 1) if op is None else op
        key = (model, branch, mask.tobytes(), kernel, op)
        if key in self.cache:
            return self.cache[key]
        k = self.spatial[:, op] if kernel == 'spatial' else self.sfr
        v = self.values[:, model, branch]
        line = np.where(mask[:, None], v[:, 6:9], 0.)
        lj = self.w[:, None, None] * k[:, :, None] * line[:, None, :]
        lt = lj.sum(axis=0)
        molecule = np.where(mask[:, None], v[:, 4:6], 0.)
        mj = self.w[:, None, None] * k[:, :, None] * molecule[:, None, :]
        mt = mj.sum(axis=0)
        def ratio(total, jac, one, two):
            valid = (total[:, one] > 0) & (total[:, two] > 0) & np.isfinite(total[:, [one, two]]).all(axis=1)
            point, score = np.full(len(total), np.nan), np.zeros((self.n, len(total)))
            point[valid] = (np.log(total[valid, one]) - np.log(total[valid, two])) / np.log(10)
            score[:, valid] = (jac[:, valid, one] / total[None, valid, one] - jac[:, valid, two] / total[None, valid, two]) / np.log(10)
            return point, score
        p, s = ratio(lt, lj, 1, 2)
        mp, ms = ratio(mt, mj, 0, 1)
        result = dict(point=p, score=s, molecule=mp, molecule_score=ms, line=lt, line_score=lj)
        self.cache[key] = result
        return result

def estimate(survey, bundle, coefficient, population=None):
    use = coefficient != 0
    if not use.any() or not np.isfinite(bundle['point'][use]).all():
        return survey.interval(np.nan, np.zeros(survey.n), population)
    return survey.interval(coefficient[use] @ bundle['point'][use], bundle['score'][:, use] @ coefficient[use], population)

def difference(a, b):
    return dict(point=a['point'] - b['point'], score=a['score'] - b['score'])

def coefficients():
    rows = json.loads((ISO / 'sfr_column_direct_20261122/bin_predictors.json').read_text())['rows']
    result = {}
    for window in (1, 10):
        selected = [r for r in rows if r['window_Myr'] == window]
        ids = np.array([r['index'] for r in selected])
        x, z, annulus = [np.array([r[k] for r in selected]) for k in ('log_SFR_midpoint', 'NH_125pc', 'annulus')]
        for level in np.unique(annulus):
            use = annulus == level
            x[use] -= x[use].mean()
            z[use] -= z[use].mean()
        for method in ('radius_only', 'NH_125pc'):
            xr = x if method == 'radius_only' else x - z * ((z @ x) / (z @ z))
            sf, nh = np.zeros(80), np.zeros(80)
            sf[ids] = xr / (xr @ x)
            if method != 'radius_only':
                zr = z - x * ((x @ z) / (x @ x))
                nh[ids] = zr / (zr @ z)
            result[window, method] = sf, nh
    saved = json.loads((SOURCE / 'SFR_coefficients.json').read_text())
    for row in saved:
        sf, nh = result[row['window_Myr'], row['conditioning']]
        np.testing.assert_allclose(sf, row['SFR'], rtol=0, atol=1e-12)
        np.testing.assert_allclose(nh, row['NH'], rtol=0, atol=1e-12)
    return result

def replay(surveys, q, saved, coefs):
    checks, error = 0, dict(point_scaled=0., se_scaled=0.)
    def check(old, new):
        nonlocal checks
        assert (old['point'] is None) == (new['point'] is None)
        if old['point'] is not None:
            for field, label in (('point', 'point_scaled'), ('standard_error', 'se_scaled')):
                np.testing.assert_allclose(new[field], old[field], rtol=5e-11, atol=1e-12)
                error[label] = max(error[label], abs(new[field] - old[field]) / max(1., abs(old[field])))
            np.testing.assert_allclose(new['interval_95'], old['interval_95'], rtol=5e-11, atol=3e-12)
        checks += 1
    def branch(row):
        a = surveys[row['cohort']]
        b = BRANCHES.index(row['branch'])
        mask = q[row['cohort']][:, :, b].all(axis=1)
        return a, b, mask
    def effect(row):
        a = surveys[row['cohort']]
        one, two = EFFECTS[row['effect']]
        mask = np.take(q[row['cohort']], [one, two], axis=2).all(axis=(1, 2))
        op = 0 if row['effect'] == 'source' else 1
        def pair(model):
            return difference(a.bundle(model, one, mask, op=op), a.bundle(model, two, mask, op=op))
        return a, pair
    for row in saved['profiles']:
        a, b, mask = branch(row)
        d = a.bundle(SIGMA.index(row['sigma_km_s']), b, mask)
        j = REGIONS.index(row['region'])
        check(row['log_R_W'], a.interval(d['point'][j] + OFFSET, d['score'][:, j]))
        check(row['log_R_molecular'], a.interval(d['molecule'][j], d['molecule_score'][:, j]))
        for line in range(3):
            check(row['line_luminosities_erg_s'][line], a.interval(d['line'][j, line], d['line_score'][:, j, line]))
    for row in saved['paired_sigma_changes']:
        a, b, mask = branch(row)
        d, base = a.bundle(SIGMA.index(row['sigma_km_s']), b, mask), a.bundle(1, b, mask)
        j = REGIONS.index(row['region'])
        check(row['log_R_W_minus_sigma2'], a.interval(d['point'][j] - base['point'][j], d['score'][:, j] - base['score'][:, j]))
        check(row['log_R_molecular_minus_sigma2'], a.interval(d['molecule'][j] - base['molecule'][j], d['molecule_score'][:, j] - base['molecule_score'][:, j]))
        for line in range(3):
            if min(d['line'][j, line], base['line'][j, line]) > 0:
                point = (np.log(d['line'][j, line]) - np.log(base['line'][j, line])) / np.log(10)
                score = (d['line_score'][:, j, line] / d['line'][j, line] - base['line_score'][:, j, line] / base['line'][j, line]) / np.log(10)
                new = a.interval(point, score)
            else:
                new = a.interval(np.nan, np.zeros(a.n))
            check(row['log_line_gains'][line], new)
    for row in saved['effects']:
        a, pair = effect(row)
        d = pair(SIGMA.index(row['sigma_km_s']))
        j = REGIONS.index(row['region'])
        check(row['response_dex'], a.interval(d['point'][j], d['score'][:, j]))
    for row in saved['paired_effect_changes']:
        a, pair = effect(row)
        d = difference(pair(SIGMA.index(row['sigma_km_s'])), pair(1))
        j = REGIONS.index(row['region'])
        check(row['response_minus_sigma2_dex'], a.interval(d['point'][j], d['score'][:, j]))
    outercoef = np.zeros(19)
    dx = np.arange(8.5, 15.) - 11.5
    outercoef[8:15] = dx / (dx @ dx)
    for row in saved['outer_slopes']:
        a = surveys['outer']
        b = BRANCHES.index(row['branch'])
        mask = q['outer'][:, :, b].all(axis=1)
        d = a.bundle(SIGMA.index(row['sigma_km_s']), b, mask)
        check(row['outer_slope_dex_kpc'], estimate(a, d, outercoef))
    for row in saved['paired_outer_slope_changes']:
        a = surveys['outer']
        b = BRANCHES.index(row['branch'])
        mask = q['outer'][:, :, b].all(axis=1)
        d = difference(a.bundle(SIGMA.index(row['sigma_km_s']), b, mask), a.bundle(1, b, mask))
        check(row['outer_slope_minus_sigma2'], estimate(a, d, outercoef))
    a = surveys['global']
    mask = np.take(q['global'], [0, 4], axis=2).all(axis=(1, 2))
    for row in saved['SFR']:
        b, model = BRANCHES.index(row['branch']), SIGMA.index(row['sigma_km_s'])
        d = a.bundle(model, b, mask, 'sfr')
        sf, nh = coefs[row['window_Myr'], row['conditioning']]
        check(row['SFR_slope'], estimate(a, d, sf))
        if 'NH_slope' in row:
            check(row['NH_slope'], estimate(a, d, nh))
            radius = coefs[row['window_Myr'], 'radius_only'][0]
            check(row['NH_minus_radius_SFR_slope'], estimate(a, d, sf - radius))
    for row in saved['paired_SFR_changes']:
        b, model = BRANCHES.index(row['branch']), SIGMA.index(row['sigma_km_s'])
        d = difference(a.bundle(model, b, mask, 'sfr'), a.bundle(1, b, mask, 'sfr'))
        sf = coefs[row['window_Myr'], row['conditioning']][0]
        check(row['SFR_slope_minus_sigma2'], estimate(a, d, sf))
    for row in saved['coverage']:
        a, b, mask = branch(row)
        j = REGIONS.index(row['region'])
        op = 0 if b < 2 else 1
        wk = a.mass * a.spatial[:, op, j]
        np.testing.assert_allclose(row['unmatched_mass_fraction'], wk[~mask].sum() / wk.sum(), rtol=1e-12)
    assert checks == 1974, checks
    return dict(complete=True, estimates=checks, coverage_rows=12, max_scaled_errors=error,
                method='Independent sum-of-weighted-values derivatives and block-centered finite-population variance;FWL residual coefficients independently reproduce saved QR coefficients.')
