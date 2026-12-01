"""PBS-only CLAWS estimator bridge, velocity stacking and matched model gas."""
import hashlib
import json
import os
from pathlib import Path
import sys

import h5py
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from scipy.ndimage import binary_propagation, map_coordinates

from methods import measurement, rebin_shift, smooth_sample, velocity_unit_scale, weighted_quantile, weights

ROOT = Path(__file__).resolve().parent
ISO = ROOT.parent
sys.path.insert(0, str(ISO/'observational_benchmark_wcsfix_20261124'))
sys.path.insert(0, str(ISO/'paws_CO12_benchmark_20261124'))
sys.path.insert(0, str(ISO/'sigmaNT_fullparent_assessment_20261124'))
from fits_wcs import celestial_wcs
from paws_headers import velocity_lsr, sky_wcs
from physical_units import NU, conversion

DATA = ISO/'observational_benchmark_20261124/data'
CENTER = (202.46958333333333, 47.19527777777778)
DISTANCE = 8.58e6
INC = np.deg2rad(22.)
REGIONS = ((.5, 6.), (1., 6.), (2., 6.), (3., 6.), (4., 6.), (.5, 2.), (2., 4.))
SEED = 2026112505194


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(name, value):
    (ROOT/name).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n')


def radius_from_sky(ra, dec, pa=173.):
    a, d = np.deg2rad(ra), np.deg2rad(dec)
    a0, d0 = np.deg2rad(CENTER)
    denominator = np.sin(d0)*np.sin(d)+np.cos(d0)*np.cos(d)*np.cos(a-a0)
    east = np.cos(d)*np.sin(a-a0)/denominator*DISTANCE
    north = (np.cos(d0)*np.sin(d)-np.sin(d0)*np.cos(d)*np.cos(a-a0))/denominator*DISTANCE
    phi = np.deg2rad(pa)
    return np.hypot(east*np.sin(phi)+north*np.cos(phi), (-east*np.cos(phi)+north*np.sin(phi))/np.cos(INC))/1000.


def map_on_sky(path, ra, dec):
    header = fits.getheader(path)
    image = np.squeeze(np.asarray(fits.getdata(path), float))
    assert image.ndim == 2
    wcs = celestial_wcs(header) if header.get('NAXIS', 2) > 2 else WCS(header).celestial
    x, y = wcs.world_to_pixel_values(ra, dec)
    return map_coordinates(image, [y, x], order=1, mode='constant', cval=np.nan), header


def published_maps():
    # Native maps retain the survey's prior-channel integration. This is a
    # reconstruction from released products, not a re-reduction of raw scans.
    reference = fits.getheader(ROOT/'data/ngc5194_c18o10_mom0.fits')
    wcs = WCS(reference).celestial
    y, x = np.indices((reference['NAXIS2'], reference['NAXIS1']))
    ra, dec = wcs.pixel_to_world_values(x, y)
    arrays = {}
    for line in ('tco10', 'c18o10', 'co21'):
        for tag in ('mom0', 'emom0'):
            arrays[line, tag], _ = map_on_sky(ROOT/f'data/ngc5194_{line}_{tag}.fits', ra, dec)
    # Smooth the CO21 *weight* map to27arcsec. Uncertainty-map convolution is
    # not treated as propagated noise; selection uses released rare-line errors.
    co_path = ROOT/'data/ngc5194_co21_mom0.fits'
    co = np.squeeze(np.asarray(fits.getdata(co_path), float))
    ch = fits.getheader(co_path)
    cw = WCS(ch).celestial
    native = ch['BMAJ']*3600.
    pixel = proj_plane_pixel_scales(cw)*3600.
    assert native <= 27.
    cx, cy = cw.world_to_pixel_values(ra, dec)
    matched, support = smooth_sample(co[None], np.isfinite(co), np.sqrt(27.**2-native**2)/np.sqrt(8*np.log(2))/pixel, cx, cy)
    arrays['co21', 'weight27'] = matched[0]
    # Also reconstruct the nominal half-beam hex sampling. The original grid
    # phase/stack table is not public, so retain both samplings transparently.
    hx, hy = [], []
    spacing = 27./2
    for j in range(-20, 21):
        for i in range(-20, 21):
            hx.append((i+.5*(j % 2))*spacing)
            hy.append(j*spacing*np.sqrt(3)/2)
    e, n = np.deg2rad(np.asarray(hx)/3600), np.deg2rad(np.asarray(hy)/3600)
    a0, d0 = np.deg2rad(CENTER)
    denominator = np.cos(d0)-n*np.sin(d0)
    hex_ra = np.rad2deg(a0+np.arctan2(e, denominator))
    hex_dec = np.rad2deg(np.arctan2(np.sin(d0)+n*np.cos(d0), np.hypot(denominator, e)))
    xx, yy = wcs.world_to_pixel_values(hex_ra, hex_dec)
    hex_arrays = {key: map_coordinates(value, [yy, xx], order=1, mode='constant', cval=np.nan) for key, value in arrays.items()}
    hex_support = map_coordinates(support.astype(float), [yy, xx], order=1, mode='constant', cval=0.) >= .999
    rows = []
    for label, sample in [('native_cartesian', (ra, dec, arrays, support)),
                          ('half_beam_hex_reconstruction', (hex_ra, hex_dec, hex_arrays, hex_support))]:
        rr, dd, data, valid_weight = sample
        for radial in ((0., 6.), (.5, 6.), (.5, 2.), (2., 6.)):
            radius = radius_from_sky(rr, dd, pa=172.)
            mask = (radius >= radial[0]) & (radius < radial[1]) & valid_weight
            mask &= np.isfinite(data['co21', 'weight27']) & (data['co21', 'weight27'] > 0)
            for line in ('tco10', 'c18o10'):
                mask &= np.isfinite(data[line, 'mom0']) & np.isfinite(data[line, 'emom0']) & (data[line, 'emom0'] > 0)
            for threshold in (None, 5.):
                use = mask.copy()
                if threshold:
                    for line in ('tco10', 'c18o10'):
                        use &= data[line, 'mom0'] > threshold*data[line, 'emom0']
                w13, w18, prior = [data[key][use] for key in [('tco10', 'mom0'), ('c18o10', 'mom0'), ('co21', 'weight27')]]
                result = dict(grid=label, region_kpc=list(radial), detection_threshold=threshold,
                              pixels=int(use.sum()), ratio_of_sums=float(w13.sum()/w18.sum()) if w18.sum() else None)
                positive = (w13 > 0) & (w18 > 0)
                if positive.any():
                    ratio = w18[positive]/w13[positive]
                    result.update(C18O_to_13CO_CO21_weighted_quantiles=[weighted_quantile(ratio, prior[positive], q) for q in (.16, .5, .84)],
                                  positive_ratio_pixels=int(positive.sum()),
                                  positivity_is_additional_selection=threshold is None)
                rows.append(result)
    save('published_statistic_reconstruction.json', dict(rows=rows,
        published_definition='denBrok2022eq8: CO21-weighted MEDIAN of local ratios, not total-flux ratio; Table6 summarizes significant stacked points.',
        target_C18O_to_13CO=.23, exact_publication_reproduction=False,
        remaining_differences='Original half-beam hex grid phase is unspecified; both native pixels and nominal hex reconstruction retained. Release masks use CO21 whereas paper describes HI beyond0.23r25. Original per-bin stack/selection table not supplied; local-ratio and stacked-bin summaries remain distinct.',
        no_assumption_that_reconstruction_must_equal_target=True))
    # Released33arcsec moments on exactly the original comparison footprints.
    old = ISO/'disk_only_benchmark_envfix_20261124'
    with np.load(old/'observational_spectra.npz') as f:
        regions = f['regions'].copy()
    h = fits.getheader(DATA/'ngc5194_c18o10.fits')
    y, x = np.indices((h['NAXIS2'], h['NAXIS1']))
    rr, dd = celestial_wcs(h).pixel_to_world_values(x, y)
    maps = [map_on_sky(DATA/f'ngc5194_{line}_mom0_33as.fits', rr, dd)[0] for line in ('tco10', 'c18o10')]
    rows = []
    for j, lo in enumerate((.5, 1., 2., 3., 4.)):
        assert np.isfinite(np.asarray(maps)[:, regions[j]]).all()
        point = [float(m[regions[j]].mean()) for m in maps]
        rows.append(dict(region_kpc=[lo, 6.], mean_W13_W18=point, ratio_of_sums=point[0]/point[1]))
    save('released_moments_same_apertures.json', dict(rows=rows, rare_line_detection_selection=False,
        scope='Same original spatial support; survey CO-prior velocity mask differs from a global broad integral.'))


def cubes(beam):
    reference = fits.getheader(DATA/'ngc5194_c18o10.fits')
    y, x = np.indices((reference['NAXIS2'], reference['NAXIS1']))
    ra, dec = celestial_wcs(reference).pixel_to_world_values(x, y)
    images, axes, supports = [], [], []
    paths = [ISO/'paws_CO12_benchmark_20261124/data/paws-30m-12co10-23as-cube.fits.gz',
             DATA/'ngc5194_tco10.fits', DATA/'ngc5194_c18o10.fits']
    for i, path in enumerate(paths):
        h = fits.getheader(path)
        image = np.squeeze(np.asarray(fits.getdata(path), float))
        assert image.ndim == 3 and h['BUNIT'].strip() in ('K', 'K (Tmb)')
        if i == 0:
            axis, wcs = velocity_lsr(h), sky_wcs(h)
        else:
            assert h['CUNIT3'].upper() == 'M/S'
            axis = (h['CRVAL3']+(np.arange(len(image))+1-h['CRPIX3'])*h['CDELT3'])/1000.
            wcs = celestial_wcs(h)
        valid = np.isfinite(image).all(axis=0)
        native = h['BMAJ']*3600.
        assert native <= beam and np.isclose(h['BMAJ'], h['BMIN'])
        sigma = np.sqrt(beam**2-native**2)/np.sqrt(8*np.log(2))/(proj_plane_pixel_scales(wcs)*3600.)
        sx, sy = wcs.world_to_pixel_values(ra, dec)
        sampled, support = smooth_sample(image, valid, sigma, sx, sy)
        images.append(sampled)
        supports.append(support)
        axes.append(axis)
    return images, axes, np.logical_and.reduce(supports), radius_from_sky(ra, dec)


def stacking():
    rows, spectra, prior_checks = [], {}, []
    for beam in (27., 33.):
        images, axes, supported, radius = cubes(beam)
        v = axes[0]
        off = ((v >= 180) & (v < 300)) | ((v > 680) & (v <= 760))
        _, design = weights(v, (300., 680.), off, 1)
        flat = images[0].reshape(len(v), -1)
        baseline = design @ (np.linalg.pinv(design[off]) @ flat[off])
        corrected = (flat-baseline).reshape(images[0].shape)
        residual = corrected[off]
        noise = 1.4826*np.median(abs(residual-np.median(residual, axis=0)), axis=0)
        line_channels = ((v >= 300) & (v <= 680))[:, None, None]
        low = (corrected > 2*noise[None]) & line_channels
        high = (corrected > 4*noise[None]) & line_channels
        structure = np.zeros((3, 3, 3), bool)
        structure[:, 1, 1] = True
        mask = binary_propagation(high, structure=structure, mask=low)
        denominator = np.sum(np.where(mask, corrected, 0.), axis=0)
        center = np.full(denominator.shape, np.nan)
        valid_center = supported & (denominator > 0) & np.isfinite(noise) & (noise > 0)
        center[valid_center] = np.sum(np.where(mask, corrected*v[:, None, None], 0.), axis=0)[valid_center]/denominator[valid_center]
        prior_path = ROOT/'data/paws-30m-12co10-23as-mom1.fits.gz'
        prior_header = fits.getheader(prior_path)
        scale = velocity_unit_scale(prior_header.get('BUNIT', ''))
        diagnostic = dict(beam_arcsec=beam, released_BUNIT=prior_header.get('BUNIT'),
            released_native_beam_arcsec=float(prior_header['BMAJ']*3600),
            adopted_prior='Centroid derived from frequency-reconstructed CO cube at matched beam; no rare-line velocity selection.',
            published_map_used_for_alignment=False)
        if scale is None:
            diagnostic.update(compared_pixels=0, status='published_moment1_unit_unconfirmed',
                note='Released moment1 has nonvelocity BUNIT despite README velocity description. No unit conversion inferred; this auxiliary crosscheck is unavailable. Primary CO-cube prior remains independently defined.')
        else:
            prior_image = np.squeeze(np.asarray(fits.getdata(prior_path), float))*scale
            reference = fits.getheader(DATA/'ngc5194_c18o10.fits')
            gy, gx = np.indices(center.shape)
            ra, dec = celestial_wcs(reference).pixel_to_world_values(gx, gy)
            px, py = sky_wcs(prior_header).world_to_pixel_values(ra, dec)
            released = map_coordinates(prior_image, [py, px], order=1, mode='constant', cval=np.nan)
            cube_header = fits.getheader(ISO/'paws_CO12_benchmark_20261124/data/paws-30m-12co10-23as-cube.fits.gz')
            converted = 299792.458*(1-cube_header['ALTRVAL']*(1-released/299792.458)/115271201800.)
            check = valid_center & np.isfinite(released)
            diagnostic.update(compared_pixels=int(check.sum()), status='declared_velocity_unit_diagnostic',
                median_CO_centroid_minus_released_as_absolute_km_s=float(np.median((center-released)[check])) if check.any() else None,
                median_CO_centroid_minus_released_as_relative_km_s=float(np.median((center-converted)[check])) if check.any() else None)
        prior_checks.append(diagnostic)
        relative = np.arange(-160., 160.1, 4.)
        shifted = np.full((3, len(relative), *center.shape), np.nan)
        for yy, xx in zip(*np.where(valid_center)):
            for line in range(3):
                value = rebin_shift(axes[line], images[line][:, yy, xx], center[yy, xx], relative)
                if value is not None:
                    shifted[line, :, yy, xx] = value
        supported_shift = valid_center & np.isfinite(shifted).all(axis=(0, 1))
        for aperture, (lo, hi) in enumerate(REGIONS):
            base = supported & (radius >= lo) & (radius < hi)
            use = supported_shift & base
            if use.sum() < 10:
                rows.append(dict(beam_arcsec=beam, region_kpc=[lo, hi], status='insufficient_CO_prior_support', pixels=int(use.sum())))
                continue
            stack = shifted[:, :, use].mean(axis=2).T
            spectra[f'b{int(beam)}_a{aperture}'] = stack
            rel_off = (abs(relative) >= 100) & (abs(relative) <= 160)
            for width in (30., 60., 100., 160.):
                for degree in (0, 1):
                    result = measurement(stack, relative, (-width/2, width/2), rel_off, degree, SEED+aperture)
                    rows.append(dict(**result, method='CO10_velocity_aligned', beam_arcsec=beam,
                        region_kpc=[lo, hi], pixels=int(use.sum()), geometric_pixels=int(base.sum()),
                        CO_prior_support_fraction=float(use.sum()/base.sum()),
                        primary=(beam == 33. and (lo, hi) == (2., 6.) and width == 100. and degree == 1)))
            # Same footprint unshifted: isolate alignment/window changes from
            # changing the CO-prior support. Keep each line's native velocity axis.
            for window, off_windows in [((300., 680.), (180., 300., 680., 760.)),
                                        ((200., 800.), (-200., 100., 900., 1150.))]:
                point = []
                for line in range(3):
                    axis = axes[line]
                    if axis.min() > window[0] or axis.max() < window[1]:
                        point.append(None)
                        continue
                    broad_off = ((axis >= off_windows[0]) & (axis < off_windows[1])) | ((axis > off_windows[2]) & (axis <= off_windows[3]))
                    w, _ = weights(axis, window, broad_off, 1)
                    point.append(float(w @ images[line][:, use].mean(axis=1)))
                rows.append(dict(method='unshifted_same_CO_prior_footprint', beam_arcsec=beam,
                    region_kpc=[lo, hi], pixels=int(use.sum()), window_km_s=list(window), mean_W=point,
                    CO13_to_18=float(point[1]/point[2]) if point[2] else None))
        spectra[f'b{int(beam)}_center'] = center
        spectra[f'b{int(beam)}_support'] = supported_shift
    np.savez_compressed(ROOT/'aligned_spectra.npz', relative_velocity=relative, **spectra)
    save('stacking_results.json', dict(rows=rows,
        primary='33arcsec,2-6kpc,100km/s full width,affine residual baseline,noise block4; all choices retained.',
        prior='PAWS12CO10 centroid at the matched beam,4sigma seed grown into2sigma channels; no13CO/C18O detection or sign cut. CO-prior support remains a selection and is reported.',
        interpolation='Channel-overlap flux-conserving rebin; same support for all3lines and all relative channels.',
        uncertainty='Conditional fixed-velocity-field,noise-only off-line moving-block residual resampling of aperture means; calibration,velocity-prior error,baseline nonstationarity and missed line wings excluded. A bounded interval is not promised.',
        no_model_comparison_on_changed_footprint=True))
    save('PAWS_velocity_prior_checks.json', dict(rows=prior_checks, rare_line_data_used_to_select_velocity=False))


def model_gas():
    parent = ISO/'disk_only_benchmark_envfix_20261124'
    with np.load(parent/'geometry.npz') as f:
        kernel, identity = f['kernel'].copy(), f['parent_rows'].copy()
    with h5py.File(ISO/'sigmaNT_fullparent_20261124/sample.h5') as f:
        g = f['global']
        np.testing.assert_array_equal(identity, g['parent_row'][:])
        mass, nuclei, pi, strata, population = [g[k][:] for k in ('mass', 'nuclei', 'pi', 'stratum', 'population')]
    with np.load(ISO/'sigmaNT_fullparent_20261124/population_sigma.npz') as f:
        clump, qualified = f['values'][:2048].copy(), f['qualified'][:2048].copy()
    with np.load(ISO/'derived_cache_population_20261120/population_diagnostic.npz') as f:
        no = f['audit_values'].reshape(4096, 2, 5, 27)[:2048, 0].copy()
        nq = f['audit_inclusion_mask'].reshape(4096, 2, 5)[:2048, 0].copy()
    mask = qualified[:, :, 0].all(axis=1) & nq[:, 0]
    assert mask.sum() == 1875
    states = np.concatenate([clump[:, :, 0], no[:, None, 0]], axis=1)
    def estimate(value):
        variance = 0.
        for h in np.unique(strata):
            x = value[strata == h]
            m, n = len(x), int(population[h])
            if m < n:
                assert m >= 2
                variance += m*(1-m/n)/(m-1)*float(np.sum((x-x.mean())**2))
        se = float(np.sqrt(variance))
        return dict(point=float(value.sum()), nominal_SE=se, nominal_interval_95=[float(value.sum()-1.96*se), float(value.sum()+1.96*se)])
    def ratio(one, two):
        a, b = float(one.sum()), float(two.sum())
        assert min(a, b) > 0
        result = estimate((one/a-two/b)/np.log(10))
        result['point'] = np.log10(a/b)
        result['nominal_interval_95'] = [result['point']-1.96*result['nominal_SE'], result['point']+1.96*result['nominal_SE']]
        return result
    rows = []
    previous = json.loads((parent/'model_three_line_profiles.json').read_text())['rows']
    for angle, rotation in enumerate((0., 90.)):
        for model, label in enumerate(('clump_sigma1', 'clump_sigma2', 'clump_sigma4', 'no_clump_sigma2')):
            state = np.where(mask[:, None], states[:, model], 0.)
            for j, lo in enumerate((.5, 1., 2., 3., 4.)):
                k = kernel[:, angle, j]
                gas = mass/pi*k
                h2 = gas*.76*2*state[:, 2]
                hi = gas*.76*state[:, 21]
                lines = nuclei[:, None]/pi[:, None]*k[:, None]*state[:, 6:9]*conversion(NU)
                old = next(r for r in previous if r['model'] == label and r['rotation_deg'] == rotation and r['region_kpc'] == [lo, 6.])
                np.testing.assert_allclose([a['point'] for a in old['mean_W_CO12_CO13_C18O']], lines.sum(axis=0), rtol=5e-11, atol=1e-13)
                np.testing.assert_allclose(old['known_H2_Sigma_Msun_pc2']['point'], h2.sum(), rtol=5e-11)
                alpha = ratio(h2/.76, lines[:, 0])
                rows.append(dict(model=label, rotation_deg=rotation, region_kpc=[lo, 6.],
                    known_H2_hydrogen_only_Sigma_sky=estimate(h2), known_HI_hydrogen_only_Sigma_sky=estimate(hi),
                    known_molecular_gas_with_model_He_Sigma_sky=estimate(h2/.76),
                    all_sampled_gas_Sigma_sky=estimate(gas), W12=estimate(lines[:, 0]),
                    log10_alpha_CO_with_model_He=alpha, alpha_CO_with_model_He=float(10**alpha['point']),
                    unknown_or_unmatched_gas_mass_fraction=float(gas[~mask].sum()/gas.sum())))
    save('model_gas_decomposition.json', dict(rows=rows, independent_previous_point_replays=160,
        common_draws=1875, raw_draws=2048, mean_surface_units='Msun/pc2 projected sky; multiply Sigma by cos22deg for face-on. W is observed Kkm/s; alpha=Sigma_sky/W=Sigma_faceon/(Wcosi).',
        identity='Wobs/Wmodel=(Sigma_mol_obs/Sigma_mol_model)*(alpha_model/alpha_obs), matching aperture,He and inclination conventions.',
        observational_independent_molecular_mass_available=False,
        interpretation='A CO-derived observed gas mass assuming alphaCO is not an independent gas/emissivity decomposition. No numerical X-times/Y-times attribution is claimed without matched independent dust/HI constraints.',
        uncertainties='Qualified component only. Missing H2/light unbounded. Nominal first-stage intervals uncalibrated; physical errors excluded.'))


def replay_saved_broad():
    parent = ISO/'disk_only_benchmark_envfix_20261124'
    with np.load(parent/'three_line_spectra.npz') as f:
        axes = [f['velocity_CO12'].copy(), f['velocity_rare'].copy()]
        spectra = [f['spectrum_CO12'].copy(), f['spectrum_rare'].copy()]
    previous = json.loads((parent/'observed_three_line_profiles.json').read_text())['rows']
    rows = []
    for j, lo in enumerate((.5, 1., 2., 3., 4.)):
        points = []
        for axis, spec in zip(axes, spectra):
            off = ((axis >= 180) & (axis < 300)) | ((axis > 680) & (axis <= 760))
            w, _ = weights(axis, (300., 680.), off, 1)
            points.extend((w @ spec[j]).tolist())
        old = next(r for r in previous if r['region_kpc'] == [lo, 6.] and r['line_window_km_s'] == [300., 680.] and r['baseline_degree'] == 1)
        np.testing.assert_allclose(points, old['mean_W_CO12_CO13_C18O_K_km_s'], rtol=1e-11, atol=1e-13)
        rows.append(dict(region_kpc=[lo, 6.], mean_W=points, CO13_to_18=points[1]/points[2]))
    save('previous_broad_replay.json', dict(passed=True, independent_point_replays=15, rows=rows,
        scope='Independent linear-operator replay of saved three-line spectra; this verifies arithmetic, not publication-estimator equivalence.'))


def main():
    assert int(os.environ.get('PBS_NCPUS', '0')) > 0
    manifest = json.loads((ROOT/'manifest.json').read_text())
    for path, digest in manifest['hashes'].items():
        assert sha(path) == digest, path
    replay_saved_broad()
    published_maps()
    prior = ISO/'observational_bridge_20261125'
    replayed = ('previous_broad_replay.json', 'published_statistic_reconstruction.json', 'released_moments_same_apertures.json')
    for name in replayed:
        assert sha(ROOT/name) == sha(prior/name), ('Earlier completed diagnostic changed', name)
    save('prior_output_replay.json', dict(passed=True, byte_identical_outputs=list(replayed),
        primary_spectral_statistic_changed=False, auxiliary_malformed_map_diagnostic_skipped=True))
    stacking()
    model_gas()
    outputs = [ROOT/name for name in ('published_statistic_reconstruction.json', 'released_moments_same_apertures.json',
                                     'aligned_spectra.npz', 'stacking_results.json', 'model_gas_decomposition.json', 'previous_broad_replay.json', 'PAWS_velocity_prior_checks.json', 'prior_output_replay.json')]
    save('review.json', dict(complete=True, manifest_sha256=sha(ROOT/'manifest.json'),
        output_hashes={str(path): sha(path) for path in outputs}, cloud_integrations=0,
        surrogate_training=False, paper_updated=False,
        full_CLAWS_publication_reproduction_claimed=False, observational_agreement_claimed=False))
    print('Estimator bridge, velocity-aligned spectra and matched model gas diagnostics complete; inspect before paper changes.', flush=True)


if __name__ == '__main__':
    main()
