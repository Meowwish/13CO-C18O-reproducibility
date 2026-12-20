"""Independent reductions of archived direct states; no chemistry or surrogate."""
import argparse
import json
import os
from pathlib import Path

import h5py
import numpy as np

FREQUENCIES = np.array([115271201800., 110201354300., 109782173400.])
CONVERSION = 2.99792458e10**3/(8*np.pi*1.380649e-16*FREQUENCIES**3*1e5*3.0856775814913673e18**2)
BRANCHES = ['Full', 'Source_removed', 'Actual_exchange_off', 'Uniform_exchange_on', 'Uniform_exchange_off']
REGIONS = [f'annulus_{i}_{i+1}' for i in range(15)]+['inner_1_8', 'outer_8_15', 'disc_0_15', 'full_field']


def load(path):
    return json.loads(Path(path).read_text())


def variance(score, strata, population):
    answer = 0.
    for h in np.unique(strata):
        sample = score[strata == h]
        m, total = len(sample), int(population[h])
        assert 0 < m <= total
        if m < total:
            assert m > 1
            answer += m*(1-m/total)*np.var(sample, ddof=1)
    return float(answer)


def ratio(a, b):
    if min(a.sum(), b.sum()) <= 0:
        return None, np.zeros(len(a))
    return float(np.log10(a.sum()/b.sum())), (a/a.sum()-b/b.sum())/np.log(10)


def main():
    if os.uname().nodename.startswith('gadi-'):
        assert os.environ.get('PBS_JOBID'), 'Run cached-state reductions in PBS on Gadi'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workflow', type=Path, required=True)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    workflow, results = args.workflow, args.results
    checks, maximum_error = 0, 0.
    def compare(old, point, score, strata, population):
        nonlocal checks, maximum_error
        assert (old['point'] is None) == (point is None)
        if point is not None:
            se = np.sqrt(variance(score, strata, population))
            expected = [old['point'], old['standard_error'], *old['interval_95']]
            actual = [point, se, point-1.96*se, point+1.96*se]
            np.testing.assert_allclose(actual, expected, rtol=2e-9, atol=5e-11)
            maximum_error = max(maximum_error, float(np.max(abs(np.array(expected)-actual))))
        checks += 1
    profiles = load(results/'native/profiles.json')['rows']
    controls = load(results/'native/controls.json')
    radial = load(results/'native/radial_covariance_and_shapes.json')
    sfr = load(results/'native/SFR_controls.json')
    with np.load(workflow/'sigmaNT_fullparent_20261124/population_sigma.npz') as f:
        labels, accepted = f['values'][:, 1].copy(), f['qualified'][:, 1].copy()
    predictors = load(workflow/'sfr_column_direct_20261122/bin_predictors.json')['rows']
    coefs = {}
    for window in (1, 10):
        rows = [r for r in predictors if r['window_Myr'] == window]
        ids = np.array([r['index'] for r in rows])
        x = np.array([r['log_SFR_midpoint'] for r in rows])
        z = np.array([r['NH_125pc'] for r in rows])
        annulus = np.array([r['annulus'] for r in rows])
        dummy = np.column_stack([annulus == j for j in np.unique(annulus)]).astype(float)
        for name, design in [('radius_only', dummy), ('NH_125pc', np.column_stack([dummy, z-z.mean()]))]:
            residual = x-design@np.linalg.lstsq(design, x, rcond=None)[0]
            coefficient = np.zeros(80)
            coefficient[ids] = residual/(residual@x)
            coefs[window, name] = coefficient
    with h5py.File(workflow/'sigmaNT_fullparent_20261124/sample.h5') as f:
        for cohort, offset in [('global', 0), ('outer', 2048)]:
            group = f[cohort]
            strata, population = group['stratum'][:], group['population'][:]
            weight = group['nuclei'][:]/group['pi'][:]
            kernel, sfr_kernel = group['kernel'][:, 1], group['sfr_kernel'][:]
            valid = accepted[offset:offset+2048]
            common = valid.all(axis=1)
            state = labels[offset:offset+2048]
            def measure(branch, mask, operator):
                v = np.where(mask[:, None], state[:, branch], 0.)
                contributions = weight[:, None, None]*operator[:, :, None]*v[:, None, 6:9]*CONVERSION
                pairs = [ratio(contributions[:, j, 1], contributions[:, j, 2]) for j in range(operator.shape[1])]
                point = np.array([np.nan if p is None else p for p, _ in pairs])
                score = np.column_stack([s for _, s in pairs])
                return point, score, contributions
            spatial = [measure(b, common, kernel) for b in range(5)]
            star = [measure(b, common, sfr_kernel) for b in range(5)] if cohort == 'global' else None
            for row in [r for r in profiles if r['cohort'] == cohort]:
                b, j = BRANCHES.index(row['branch']), REGIONS.index(row['region'])
                point, score, line = spatial[b]
                compare(row['log_R_W'], None if not np.isfinite(point[j]) else point[j], score[:, j], strata, population)
                state_b = np.where(common[:, None], state[:, b], 0.)
                multiplier = weight*kernel[:, j]
                p, s = ratio(multiplier*state_b[:, 4], multiplier*state_b[:, 5])
                compare(row['log_R_molecular'], p, s, strata, population)
                raw = group['slug' if b == 1 else 'uniform' if b >= 3 else 'actual'][:]
                element = multiplier[:, None]*np.where(common[:, None], raw[:, 3:7], 0.)
                totals = element.sum(axis=0)
                if np.all(totals > 0) and np.isfinite(totals).all():
                    p = float(np.array([-1., 1., 1., -1.])@np.log10(totals))
                    s = (element/totals)@np.array([-1., 1., 1., -1.])/np.log(10)
                else:
                    p, s = None, np.zeros(len(weight))
                compare(row['log_R_availability'], p, s, strata, population)
                p, s = ratio(element[:, 1], element[:, 3])
                compare(row['log_literal_elemental_13C_to_18O'], p, s, strata, population)
                for l in range(3):
                    contribution = line[:, j, l]/row['lattice_points']
                    compare(row['mean_W_CO_13CO_C18O_K_km_s'][l], float(contribution.sum()), contribution, strata, population)
            for row in [r for r in controls['rows'] if r['cohort'] == cohort]:
                definition = controls['definitions'][row['effect']]
                one, two = [BRANCHES.index(definition[k]) for k in ('numerator', 'denominator')]
                mask = common if row['domain'] == 'five_branch_common' else valid[:, [one, two]].all(axis=1)
                a, b = measure(one, mask, kernel), measure(two, mask, kernel)
                j = REGIONS.index(row['region'])
                p = a[0][j]-b[0][j]
                compare(row['log_response'], None if not np.isfinite(p) else p, a[1][:, j]-b[1][:, j], strata, population)
            for row in [r for r in radial['adjacent'] if r['cohort'] == cohort]:
                b, (one, two) = BRANCHES.index(row['branch']), row['annuli']
                point, score, _ = spatial[b]
                p = point[two]-point[one]
                compare(row['delta_log_R_W'], None if not np.isfinite(p) else p, score[:, two]-score[:, one], strata, population)
            if cohort == 'outer':
                radii = np.arange(8.5, 15.)
                coefficient = (radii-radii.mean())/np.sum((radii-radii.mean())**2)
                outer_delta = dict(draws=int(common.sum()),
                    point=float(coefficient @ (spatial[4][0]-spatial[0][0])[8:15]),
                    standard_error=float(np.sqrt(variance((spatial[4][1]-spatial[0][1])[:,8:15] @ coefficient, strata, population))))
                assert outer_delta['draws']==1911
                paired_slopes={}
                for key,pair in controls['definitions'].items():
                    plus,minus=(spatial[BRANCHES.index(pair[side])] for side in ('numerator','denominator'))
                    y=plus[0][8:15]-minus[0][8:15]
                    u=plus[1][:,8:15]-minus[1][:,8:15]
                    paired_slopes[key]=dict(point=float(y@coefficient),
                        standard_error=float(np.sqrt(variance(u@coefficient,strata,population))))
                assert len(paired_slopes)==5
                for row in radial['outer_slopes']:
                    b = BRANCHES.index(row['branch'])
                    point, score, _ = spatial[b]
                    compare(row['outer_8_15_slope_dex_kpc'], float(coefficient@point[8:15]), score[:, 8:15]@coefficient, strata, population)
            else:
                for row in sfr['rows']:
                    coefficient = coefs[row['window_Myr'], row['conditioning']]
                    use = coefficient != 0
                    point, score, _ = star[BRANCHES.index(row['branch'])]
                    p = float(point[use]@coefficient[use]) if np.isfinite(point[use]).all() else None
                    compare(row['slope_dex_per_dex'], p, score[:, use]@coefficient[use], strata, population)
                tested = set()
                for row in sfr['paired_slope_differences']:
                    key = row['window_Myr'], row['conditioning']
                    pair = controls['definitions'][row['effect']]
                    a,b = [star[BRANCHES.index(pair[k])] for k in ('numerator','denominator')]
                    c = coefs[key]
                    use = c != 0
                    p = float((a[0][use] - b[0][use]) @ c[use])
                    influence = (a[1][:,use] - b[1][:,use]) @ c[use]
                    assert np.isfinite(p) and row['slope_difference']['point'] is not None
                    compare(row['slope_difference'], p, influence, strata, population)
                    assert (row['effect'], *key) not in tested
                    tested.add((row['effect'], *key))
                assert tested == {(effect, *key) for effect in controls['definitions'] for key in coefs}
                assert len(tested) == 20
    # Matched33arcsec disk intensities/H2/alpha from the archived2048draw states.
    with np.load(workflow/'sigmaNT_fullparent_20261124/population_sigma.npz') as f:
        values, good = f['values'][:2048].copy(), f['qualified'][:2048].copy()
    with np.load(workflow/'derived_cache_population_20261120/population_diagnostic.npz') as f:
        no = f['audit_values'].reshape(4096, 2, 5, 27)[:2048, 0, 0].copy()
        no_good = f['audit_inclusion_mask'].reshape(4096, 2, 5)[:2048, 0, 0].copy()
    domain = good[:, :, 0].all(axis=1) & no_good
    states = np.concatenate([values[:, :, 0], no[:, None]], axis=1)
    with np.load(workflow/'disk_only_benchmark_envfix_20261124/geometry.npz') as f:
        kernel = f['kernel'].copy()
    model = load(results/'model/model_three_line_profiles.json')['rows']
    gas = load(results/'bridge/model_gas_decomposition.json')['rows']
    with h5py.File(workflow/'sigmaNT_fullparent_20261124/sample.h5') as f:
        group = f['global']
        nuclei, mass, pi, strata, population = [group[k][:] for k in ('nuclei', 'mass', 'pi', 'stratum', 'population')]
    names = ['clump_sigma1', 'clump_sigma2', 'clump_sigma4', 'no_clump_sigma2']
    for row in model:
        b, angle, j = names.index(row['model']), [0., 90.].index(row['rotation_deg']), [.5, 1., 2., 3., 4.].index(row['region_kpc'][0])
        k = kernel[:, angle, j]
        v = np.where(domain[:, None], states[:, b], 0.)
        line = nuclei[:, None]/pi[:, None]*k[:, None]*v[:, 6:9]*CONVERSION
        for l in range(3):
            compare(row['mean_W_CO12_CO13_C18O'][l], float(line[:, l].sum()), line[:, l], strata, population)
        h2 = mass/pi*k*.76*2*v[:, 2]
        compare(row['known_H2_Sigma_Msun_pc2'], float(h2.sum()), h2, strata, population)
        gas_row = next(r for r in gas if all(r[key] == row[key] for key in ('model', 'rotation_deg', 'region_kpc')))
        p, s = ratio(h2/.76, line[:, 0])
        old = gas_row['log10_alpha_CO_with_model_He']
        compare(dict(point=old['point'], standard_error=old['nominal_SE'], interval_95=old['nominal_interval_95']), p, s, strata, population)
    report = dict(passed=True, independent_scalar_estimates=checks, maximum_absolute_difference=maximum_error,
        inputs='Archived direct labels,original inverse probabilities,strata,kernels and fixed SFR predictors.',
        old_statistical_code_imported=False, chemistry_calls=0, surrogate_predictions=0,
        paired_sfr_slopes_checked=len(tested), paired_sfr_keys=sorted(tested),
        common_outer_delta=outer_delta,
        paired_outer_slopes=paired_slopes,
        scope='Cached-state point/FPC-interval replay for native profiles,paired controls,adjacent contrasts,outer/SFR slopes,and matched-disk line/H2/alpha. Not physical validation or a fresh chemical solve.')
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
