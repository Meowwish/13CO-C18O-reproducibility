"""Paired survey estimators; cohorts and unknown-state limitations stay explicit."""
import json
import h5py
import numpy as np
import common_diag as c

SIGMA = (1., 2., 4.)
REGIONS = tuple([f'annulus_{r}_{r+1}' for r in range(15)] + ['inner_1_8', 'outer_8_15', 'disc_0_15', 'full_field'])
PAIRS = {}  # Only Full and Uniform/off are computed in this extension.
RW_OFFSET = 3 * np.log10(109782173400 / 110201354300)


def contrast(point, score, coefficient, design, stat):
    use = coefficient != 0
    if not use.any() or not np.isfinite(point[use]).all():
        return stat.interval(np.nan, np.zeros(len(score)), design)
    return stat.interval(float(point[use] @ coefficient[use]), score[:, use] @ coefficient[use], design)


def report(values, qualified, raw):
    import balanced_common as bc
    survey, stat = bc.survey, bc.survey.stat
    profiles, changes, effects, effect_changes, slopes, slope_changes, coverage, sfr, sfr_changes = [[] for _ in range(9)]
    with h5py.File(c.ROOT / 'sample.h5') as sample:
        for cohort in ('global', 'outer'):
            g = sample[cohort]
            offset, n = int(g.attrs['offset']), len(g['mass'])
            sl = slice(offset, offset + n)
            v, q, gas = values[sl], qualified[sl], raw[sl]
            kernel = g['kernel'][:]
            weight, mass = g['nuclei'][:] / g['pi'][:], g['mass'][:] / g['pi'][:]
            design = stat.groups(g['stratum'][:], g['population'][:])
            branch_pairs = {}
            for branch in (0, 4):
                mask = q[:, :, branch].all(axis=1)
                op = 0 if branch < 2 else 1
                k = kernel[:, op]
                pairs, molecular, light = [], [], []
                for model, sigma in enumerate(SIGMA):
                    p, s = survey.ratio(v[:, model, branch, 7:9], mask, k, weight)
                    pairs.append((p, s))
                    molecular.append(survey.ratio(v[:, model, branch, 4:6], mask, k, weight))
                    safe = np.where(mask[:, None], v[:, model, branch, 6:9], 0.)
                    wk = weight[:, None] * k
                    totals = wk.T @ safe
                    light.append((safe, totals, wk))
                    for j, region in enumerate(REGIONS):
                        line_totals = [stat.interval(float(totals[j, line]), wk[:, j] * safe[:, line], design) for line in range(3)]
                        log_rw = stat.interval(float(p[j] + RW_OFFSET), s[:, j], design)
                        profiles.append(dict(cohort=cohort, branch=c.BRANCHES[branch], sigma_km_s=sigma,
                            region=region, common_qualified_draws=int(mask.sum()), log_R_W=log_rw,
                            R_W=float(10**(p[j] + RW_OFFSET)) if np.isfinite(p[j]) else None,
                            log_R_molecular=stat.interval(float(molecular[-1][0][j]), molecular[-1][1][:, j], design),
                            line_luminosities_erg_s=line_totals))
                branch_pairs[branch] = pairs
                for model in (0, 2):
                    dp, ds = pairs[model][0] - pairs[1][0], pairs[model][1] - pairs[1][1]
                    dm, dms = molecular[model][0] - molecular[1][0], molecular[model][1] - molecular[1][1]
                    for j, region in enumerate(REGIONS):
                        gains = []
                        for line in range(3):
                            a, ta, wk = light[model]
                            b, tb, _ = light[1]
                            if min(ta[j, line], tb[j, line]) > 0:
                                point = np.log10(ta[j, line] / tb[j, line])
                                score = wk[:, j] * (a[:, line] / ta[j, line] - b[:, line] / tb[j, line]) / np.log(10)
                                gains.append(stat.interval(float(point), score, design))
                            else:
                                gains.append(stat.interval(np.nan, np.zeros(n), design))
                        changes.append(dict(cohort=cohort, branch=c.BRANCHES[branch], sigma_km_s=SIGMA[model], region=region,
                            log_R_W_minus_sigma2=stat.interval(float(dp[j]), ds[:, j], design),
                            log_R_molecular_minus_sigma2=stat.interval(float(dm[j]), dms[:, j], design),
                            log_line_gains=gains))
                for j in (15, 16, 17):
                    totalmass = float((mass * k[:, j]).sum())
                    rejected = float((mass * k[:, j] * ~mask).sum())
                    native = np.where(q[:, 1, branch, None], v[:, 1, branch, 7:9], 0.)
                    wk = weight * k[:, j]
                    known, excluded = wk @ native, (wk * ~mask) @ native
                    coverage.append(dict(cohort=cohort, branch=c.BRANCHES[branch], region=REGIONS[j],
                        sample_draws=n, common_qualified_draws=int(mask.sum()),
                        unmatched_mass_fraction=rejected / totalmass if totalmass > 0 else None,
                        excluded_known_sigma2_light_fraction=(excluded / known).tolist() if (known > 0).all() else None,
                        note='Exposure among known sigma2 states only;not a bound on missing perturbed or baseline light.'))
            for effect, (one, two) in PAIRS.items():
                mask = np.take(q, [one, two], axis=2).all(axis=(1, 2))
                op = 0 if effect == 'source' else 1
                pairs = []
                for model, sigma in enumerate(SIGMA):
                    a, sa = survey.ratio(v[:, model, one, 7:9], mask, kernel[:, op], weight)
                    b, sb = survey.ratio(v[:, model, two, 7:9], mask, kernel[:, op], weight)
                    pairs.append((a - b, sa - sb))
                    for j, region in enumerate(REGIONS):
                        effects.append(dict(cohort=cohort, effect=effect, sigma_km_s=sigma, region=region,
                            common_qualified_draws=int(mask.sum()), response_dex=stat.interval(float(a[j] - b[j]), sa[:, j] - sb[:, j], design)))
                for model in (0, 2):
                    dp, ds = pairs[model][0] - pairs[1][0], pairs[model][1] - pairs[1][1]
                    for j, region in enumerate(REGIONS):
                        effect_changes.append(dict(cohort=cohort, effect=effect, sigma_km_s=SIGMA[model], region=region,
                            response_minus_sigma2_dex=stat.interval(float(dp[j]), ds[:, j], design)))
            if cohort == 'outer':
                coefficient = np.zeros(19)
                x = np.arange(8.5, 15.)
                coefficient[8:15] = (x - x.mean()) / ((x - x.mean()) @ (x - x.mean()))
                for branch in (0, 4):
                    pairs = branch_pairs[branch]
                    for model, sigma in enumerate(SIGMA):
                        slopes.append(dict(branch=c.BRANCHES[branch], sigma_km_s=sigma,
                            outer_slope_dex_kpc=contrast(*pairs[model], coefficient, design, stat)))
                    for model in (0, 2):
                        slope_changes.append(dict(branch=c.BRANCHES[branch], sigma_km_s=SIGMA[model],
                            outer_slope_minus_sigma2=contrast(pairs[model][0] - pairs[1][0],
                                pairs[model][1] - pairs[1][1], coefficient, design, stat)))
            if cohort == 'global':
                mask = np.take(q, [0, 4], axis=2).all(axis=(1, 2))
                skernel = g['sfr_kernel'][:]
                coefficients = json.loads((c.ROOT / 'SFR_coefficients.json').read_text())
                for branch in (0, 4):
                    pairs = [survey.ratio(v[:, model, branch, 7:9], mask, skernel, weight) for model in range(3)]
                    for coef in coefficients:
                        sfcoef, nhcoef = np.array(coef['SFR']), np.array(coef['NH'])
                        meta = dict(branch=c.BRANCHES[branch], window_Myr=coef['window_Myr'],
                                    conditioning=coef['conditioning'], common_qualified_draws=int(mask.sum()))
                        for model, sigma in enumerate(SIGMA):
                            row = dict(**meta, sigma_km_s=sigma, SFR_slope=contrast(*pairs[model], sfcoef, design, stat))
                            if coef['conditioning'] != 'radius_only':
                                row['NH_slope'] = contrast(*pairs[model], nhcoef, design, stat)
                                radius = next(np.array(r['SFR']) for r in coefficients if r['window_Myr'] == coef['window_Myr'] and r['conditioning'] == 'radius_only')
                                row['NH_minus_radius_SFR_slope'] = contrast(*pairs[model], sfcoef - radius, design, stat)
                            sfr.append(row)
                        for model in (0, 2):
                            sfr_changes.append(dict(**meta, sigma_km_s=SIGMA[model],
                                SFR_slope_minus_sigma2=contrast(pairs[model][0] - pairs[1][0],
                                    pairs[model][1] - pairs[1][1], sfcoef, design, stat)))
            assert gas.shape == (n, 5, 7)
    return dict(profiles=profiles, paired_sigma_changes=changes, effects=effects, paired_effect_changes=effect_changes,
                outer_slopes=slopes, paired_outer_slope_changes=slope_changes, SFR=sfr, paired_SFR_changes=sfr_changes,
                coverage=coverage, interpretation='Full2048 parent draws per separate cohort;Full and Uniform/off only. Other three branches are uncomputed at sigma1/4,not solver failures. SFR uses common two-branch/three-sigma domain;not the previous four-branch domain. Completing the parent removes only second-stage subsampling,not first-stage or nonlinear-estimator uncertainty. Nominal normal intervals have not been validated for the simulation population. Clumped model,adopted native shielding. Matched qualified-state contributions only;pointwise finite-population survey intervals do not bound unknown emission or physical/covariate error. Independent cohorts never pooled. GasNH conditioning is not causal adjustment. Sigma probes are not calibrated bounds.')
