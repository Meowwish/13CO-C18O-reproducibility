"""PBS-only independent replay and observational-estimator sensitivity audit."""
import hashlib
import json
import os
from pathlib import Path
import sys
import h5py
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parent
ISO = ROOT.parent
SOURCE = ISO / 'observational_benchmark_wcsfix_20261124'
sys.path.insert(0, str(SOURCE))
from benchmark import BEAM_ARCSEC, REGIONS, ROTATIONS, SEED, fieller, rotate_project
from fits_wcs import celestial_wcs
from physical_units import NU, conversion

WINDOWS = ((200., 800.), (300., 700.), (350., 650.), (150., 850.))
MODELS = ('clump_sigma1', 'clump_sigma2', 'clump_sigma4', 'no_clump_sigma2')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(name, value):
    (ROOT / name).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n')


def spectral_weights(velocity, on, off, degree):
    assert not (on & off).any() and np.count_nonzero(off) >= 40
    t = (velocity-472.)/1000.
    design = np.column_stack([t**j for j in range(degree+1)])
    assert np.linalg.matrix_rank(design[off]) == degree+1
    weight = on.astype(float)
    weight[off] -= design[on].sum(axis=0) @ np.linalg.pinv(design[off])
    return weight*abs(float(np.median(np.diff(velocity)))), design


def spectral_audit():
    with np.load(SOURCE/'observational_spectra.npz') as data:
        velocity, spectrum = data['velocity'].copy(), data['spectrum'].copy()
        original_noise = {key: data['noise_block'+key].copy() for key in ('1', '4', '8')}
    reference = json.loads((SOURCE/'observational_linear_profiles.json').read_text())['rows']
    off_masks = dict(original=((velocity>=-200)&(velocity<=100))|((velocity>=900)&(velocity<=1150)),
                     expanded=((velocity>=-200)&(velocity<200))|((velocity>800)&(velocity<=1150)))
    rows, replays = [], 0
    for off_name, off in off_masks.items():
        for lo, hi in WINDOWS:
            on = (velocity>=lo)&(velocity<=hi)
            if (on & off).any():
                continue
            for degree in (0, 1, 2):
                weight, design = spectral_weights(velocity, on, off, degree)
                point = np.einsum('avl,v->al', spectrum, weight)
                fitted = np.einsum('ij,ajl->ail', np.linalg.pinv(design[off]), spectrum[:,off])
                residual = spectrum-np.einsum('vi,ail->avl', design, fitted)
                primary = off_name == 'original' and (lo, hi) == WINDOWS[0] and degree == 1
                rng = np.random.default_rng(SEED)
                noises = {}
                for length in (1, 4, 8):
                    starts = np.array([j for j in range(len(velocity)-length+1) if off[j:j+length].all()])
                    chosen = rng.choice(starts, size=(2000, int(np.ceil(len(velocity)/length))))
                    indices = (chosen[:,:,None]+np.arange(length)).reshape(2000,-1)[:,:len(velocity)]
                    synthetic = np.einsum('abvl,v->bal', residual[:,indices,:], weight)
                    if primary:
                        np.testing.assert_allclose(synthetic, original_noise[str(length)], rtol=2e-12, atol=1e-13)
                        replays += 1
                    noises[str(length)] = synthetic
                for j, region in enumerate(REGIONS):
                    if primary:
                        np.testing.assert_allclose(point[j], reference[j]['mean_W13_W18_K_km_s'], rtol=1e-13, atol=1e-14)
                        replays += 1
                    noise = {}
                    for key, synthetic in noises.items():
                        covariance = np.cov(synthetic[:,j,:], rowvar=False)
                        noise[key] = dict(covariance=covariance.tolist(),
                            line_standard_errors=np.sqrt(np.diag(covariance)).tolist(),
                            ratio_Fieller_95=fieller(*point[j], covariance))
                    rows.append(dict(region_kpc=list(region), line_window_km_s=[lo, hi],
                        off_windows=off_name, baseline_degree=degree, original_primary=primary,
                        mean_W13_W18_K_km_s=point[j].tolist(), noise_by_block_length=noise))
    assert replays == 7 and len(rows) == 84
    save('spectral_sensitivity.json', dict(rows=rows, original_replay_checks=replays,
        choices='Post-inspection sensitivity audit,not independent pre-registration. All configurations retained;no rare-line SNR/sign cuts or preferred result chosen for model agreement.',
        baseline_windows=dict(original=[[-200,100],[900,1150]], expanded=[[-200,200],[800,1150]]),
        uncertainty='Aperture spectra retain spatial correlations. Same-channel moving-block residual resampling across lines/apertures;Fieller ratios retain unbounded cases. Baseline/window choice range is not a confidence interval;calibration and finite-window completeness excluded.'))
    return rows


def released_moments():
    data = ISO/'observational_benchmark_20261124/data'
    with np.load(SOURCE/'observational_spectra.npz') as saved:
        regions = saved['regions'].copy()
    header = fits.getheader(data/'ngc5194_c18o10.fits')
    yy, xx = np.indices((header['NAXIS2'], header['NAXIS1']))
    ra, dec = celestial_wcs(header).pixel_to_world_values(xx, yy)
    maps = []
    for line in ('tco10', 'c18o10'):
        path = data/f'ngc5194_{line}_mom0_33as.fits'
        h = fits.getheader(path)
        assert h['BUNIT'].strip() == 'K km s-1'
        assert np.isclose(h['BMAJ']*3600, BEAM_ARCSEC)
        sx, sy = WCS(h).world_to_pixel_values(ra, dec)
        maps.append(map_coordinates(np.asarray(fits.getdata(path),float), [sy,sx], order=1, mode='constant', cval=np.nan))
    rows = []
    for j, region in enumerate(REGIONS):
        mask = regions[j]
        finite = mask & np.isfinite(maps).all(axis=0)
        same = int(finite.sum()) == int(mask.sum())
        means = [float(image[finite].mean()) for image in maps] if finite.any() else [None, None]
        rows.append(dict(region_kpc=list(region), original_pixels=int(mask.sum()), finite_common_pixels=int(finite.sum()),
            exactly_same_spatial_support=same, released_moment_mean_W13_W18=means,
            ratio_of_means=means[0]/means[1] if means[1] is not None and means[1] != 0 else None))
    save('released_moment_crosscheck.json', dict(rows=rows,
        scope='Published CLAWSCO(2-1)-prior spectral masks define a different estimator. Diagnostic crosscheck only;not a replacement matched-statistic benchmark. No line significance or sign cut. Any finite-map support change is explicit.'))


def interval(point, score, strata, population):
    variance = 0.
    for h in np.unique(strata):
        x = score[strata == h]
        m, n = len(x), int(population[h])
        assert 0 < m <= n and (m >= 2 or m == n)
        if m < n:
            variance += m*(1-m/n)/(m-1)*np.sum((x-x.mean())**2)
    se = float(np.sqrt(variance))
    return dict(point=float(point), standard_error=se, interval_95=[float(point-1.96*se), float(point+1.96*se)])


def log_ratio(one, two, strata, population):
    a, b = one.sum(), two.sum()
    assert min(a, b) > 0
    return interval(np.log10(a/b), (one/a-two/b)/np.log(10), strata, population)


def model_audit():
    with np.load(SOURCE/'geometry.npz') as geometry:
        kernel, parent_row = geometry['kernel'].copy(), geometry['parent_rows'].copy()
    with h5py.File(ISO/'sigmaNT_fullparent_20261124/sample.h5') as handle:
        g = handle['global']
        np.testing.assert_array_equal(g['parent_row'][:], parent_row)
        mass, nuclei, pi, strata, population, raw = [g[key][:] for key in ('mass','nuclei','pi','stratum','population','actual')]
    with np.load(ISO/'sigmaNT_fullparent_20261124/population_sigma.npz') as f:
        clump, qualified = f['values'][:2048].copy(), f['qualified'][:2048].copy()
    with np.load(ISO/'derived_cache_population_20261120/population_diagnostic.npz') as f:
        no = f['audit_values'].reshape(4096,2,5,27)[:2048,0].copy()
        no_good = f['audit_inclusion_mask'].reshape(4096,2,5)[:2048,0].copy()
    mask = qualified[:,:,0].all(axis=1) & no_good[:,0]
    assert mask.sum() == 1875
    states = np.concatenate([clump, no[:,None]], axis=1)
    original = json.loads((SOURCE/'model_linear_profiles.json').read_text())['rows']
    rows, checks, max_point_error, max_se_error = [], 0, 0., 0.
    for angle, degrees in enumerate(ROTATIONS):
        for m, label in enumerate(MODELS):
            state = np.where(mask[:,None], states[:,m,0], 0.)
            assert np.isfinite(state).all()
            for j, region in enumerate(REGIONS):
                k = kernel[:,angle,j]
                line = nuclei[:,None]/pi[:,None]*k[:,None]*state[:,6:9]*conversion(NU)[None,:]
                mean_w = [interval(line[:,l].sum(),line[:,l],strata,population) for l in range(3)]
                ratio = log_ratio(line[:,1], line[:,2], strata, population)
                old = next(r for r in original if r['rotation_deg'] == degrees and r['model'] == label and r['region_kpc'] == list(region))
                for prior, current in [(old['mean_W13_W18_K_km_s'][l],mean_w[l+1]) for l in range(2)]+[(old['log_R_13_18'],ratio)]:
                    for key in ('point','standard_error','interval_95'):
                        np.testing.assert_allclose(current[key],prior[key],rtol=5e-11,atol=1e-12)
                    max_point_error=max(max_point_error,abs(current['point']-prior['point']))
                    max_se_error=max(max_se_error,abs(current['standard_error']-prior['standard_error']))
                    checks += 1
                gas = mass/pi*k
                h2 = gas*.76*2*state[:,2]
                known_gas = gas*mask
                alpha = log_ratio(h2,line[:,0],strata,population)
                mol13 = nuclei/pi*k*state[:,4]
                mol18 = nuclei/pi*k*state[:,5]
                elements = (nuclei/pi*k) @ np.where(mask[:,None], raw[:,3:7], 0.)
                availability = elements[1]/elements[0]*elements[2]/elements[3]
                poor = state[:,3] < .1*raw[:,3]
                rows.append(dict(rotation_deg=degrees,model=label,region_kpc=list(region),
                    common_qualified_draws=int(mask.sum()), total_draws=len(mask),
                    mean_W_CO_13CO_C18O=mean_w, log_R_13_18=ratio,
                    R_availability=float(availability),literal_elemental_13C_to_18O=float(elements[1]/elements[3]),
                    log_R_molecular=log_ratio(mol13,mol18,strata,population),
                    all_sampled_gas_Sigma_Msun_pc2=interval(gas.sum(),gas,strata,population),
                    qualified_gas_Sigma_Msun_pc2=interval(known_gas.sum(),known_gas,strata,population),
                    known_H2_Sigma_Msun_pc2=interval(h2.sum(),h2,strata,population),
                    log_alpha_CO_H2_only=alpha, alpha_CO_with_model_He=float(10**alpha['point']/.76),
                    log_H2_to_13CO_Lprime=log_ratio(h2,line[:,1],strata,population),
                    log_H2_to_C18O_Lprime=log_ratio(h2,line[:,2],strata,population),
                    known_H2_CO_poor_abundance_fraction=float(h2@poor/h2.sum()),
                    unqualified_or_unmatched_gas_mass_fraction=float(gas@(~mask)/gas.sum())))
    assert checks == 96
    save('model_gas_and_independent_replay.json', dict(rows=rows, replay_estimates=checks,
        maximum_point_error=max_point_error,maximum_standard_error_error=max_se_error,
        units='All quantities use the saved matched-aperture mean surface-density kernel. W is Kkm/s;gas surface density includes model He;H2-only uses hydrogen mass fraction0.76. With-He alpha=alphaH2/0.76.',
        scope='All sampled gas mass is independent of chemical success. H2,line and isotope budgets describe the common qualified component only. No unknown-H2/light bounds. Nominal first-stage normal intervals uncalibrated. No observed H2 surface density is supplied here;brightness per mass mismatch againstM51 cannot yet be assigned to gas mass or emissivity. CO-poor abundance proxy is not an observedCO-dark fraction.'))
    return rows


def projection_normalization():
    sys.path.insert(0,str(ISO/'highres_snapshot563_lookup_v11/scripts'))
    from process_snapshot563_lookup_v11 import project_surface
    coords = (np.arange(1500)+.5)*20.-15000.
    rows=[]
    for xyz in (np.array([[0.,0.,0.]]), np.array([[2000.,-1000.,0.]])):
        for degrees in ROTATIONS:
            projected = rotate_project(xyz,degrees)
            field = project_surface(projected,np.array([200.]),np.ones(1),30000.,1500)
            total=float(field.sum()*20**2)
            centroid=np.array([coords@field.sum(axis=1),coords@field.sum(axis=0)])/field.sum()
            np.testing.assert_allclose(total,1.,rtol=.02,atol=0.)
            np.testing.assert_allclose(centroid,projected[0,:2],rtol=0.,atol=30.)
            rows.append(dict(xyz_pc=xyz[0].tolist(),rotation_deg=degrees,
                integrated_unit_surface_mass=total,centroid_pc=centroid.tolist(),
                expected_centroid_pc=projected[0,:2].tolist(),centroid_error_pc=(centroid-projected[0,:2]).tolist()))
    lsun_per_lprime=1/conversion(NU)/3.828e33
    np.testing.assert_allclose(lsun_per_lprime/(NU/1e9)**3,3.199e-11,rtol=.002)
    save('projection_normalization.json',dict(passed=True,rows=rows,
        Lsun_per_Lprime=lsun_per_lprime.tolist(),brightness_conversion_contract=True,
        tolerance='2% integrated mass and30pc centroid diagnostic,not a flux renormalization. Actual pixel quadrature/discretization retained unchanged.'))


def main():
    assert int(os.environ.get('PBS_NCPUS','0')) > 0
    manifest=json.loads((ROOT/'manifest.json').read_text())
    for path,digest in manifest['hashes'].items():
        assert sha(path)==digest,path
    projection_normalization()
    observed=spectral_audit()
    released_moments()
    models=model_audit()
    from audit_figures import draw
    draw(observed,models)
    paths=[ROOT/name for name in ('spectral_sensitivity.json','released_moment_crosscheck.json',
        'model_gas_and_independent_replay.json','projection_normalization.json')]+[*ROOT.glob('*.png'),*ROOT.glob('*.pdf')]
    save('review.json',dict(complete=True,manifest_sha256=sha(ROOT/'manifest.json'),
        output_hashes={str(p):sha(p) for p in paths},cloud_integrations=0,
        surrogate_training=False,production_approved=False,physical_adequacy_approved=False))
    print('Observational-estimator sensitivity and matched gas audit complete;no fiducial promotion.',flush=True)


if __name__=='__main__':
    main()
