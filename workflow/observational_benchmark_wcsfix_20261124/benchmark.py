"""Matched spatial/linear-estimator CLAWS benchmark using existing direct states."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import h5py
import numpy as np
from astropy.io import fits
from astropy.wcs.utils import proj_plane_pixel_scales
from fits_wcs import celestial_wcs
from scipy.ndimage import gaussian_filter, map_coordinates
from projection_math import splat

ROOT = Path(__file__).resolve().parent
ISO = ROOT.parent
FAILED = ISO / 'observational_benchmark_20261124'
DATA = FAILED / 'data'
ASSESS = ISO / 'sigmaNT_fullparent_assessment_20261124'
sys.path.append(str(ASSESS))
from stats_core import Survey
from physical_units import conversion, NU

DISTANCE_PC = 8.58e6
INC = np.deg2rad(22.)
PA = np.deg2rad(173.)
CENTER = (202.46958333333333, 47.19527777777778)
BEAM_ARCSEC = 33.
REGIONS = ((.5,2.),(2.,4.),(4.,6.),(.5,6.))
ROTATIONS = (0.,90.)
BOOTSTRAPS = 2000
SEED = 2026112405194
WEIGHTS = None
PROJECT = None


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(name, value):
    (ROOT / name).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n')


def baseline_weights(v, on, off):
    """Linear window integral after an off-line-only affine baseline fit."""
    design = np.column_stack((np.ones(len(v)), (v-472.)/1000.))
    assert np.count_nonzero(off) >= 40 and not (on & off).any()
    weights = on.astype(float)
    weights[off] -= design[on].sum(axis=0) @ np.linalg.pinv(design[off])
    return weights * abs(float(np.median(np.diff(v)))), design


def fieller(x, y, covariance):
    z2 = 1.96**2
    a = y*y-z2*covariance[1,1]
    b = -2*(x*y-z2*covariance[0,1])
    c = x*x-z2*covariance[0,0]
    disc = b*b-4*a*c
    result = dict(point=float(x/y) if y != 0 else None, bounded=False, interval_95=None)
    if a > 0 and disc >= 0:
        result.update(bounded=True, interval_95=[float((-b-np.sqrt(disc))/(2*a)),float((-b+np.sqrt(disc))/(2*a))])
    return result


def offsets(ra, dec):
    """Gnomonic offsets about the adopted centre,with angular distances in pc."""
    a, d = np.deg2rad(ra), np.deg2rad(dec)
    a0, d0 = np.deg2rad(CENTER)
    delta = a-a0
    denominator = np.sin(d0)*np.sin(d)+np.cos(d0)*np.cos(d)*np.cos(delta)
    east = np.cos(d)*np.sin(delta)/denominator*DISTANCE_PC
    north = (np.cos(d0)*np.sin(d)-np.sin(d0)*np.cos(d)*np.cos(delta))/denominator*DISTANCE_PC
    return east, north


def rotate_project(xyz, degrees):
    phi = np.deg2rad(degrees)
    major = xyz[:,0]*np.cos(phi)-xyz[:,1]*np.sin(phi)
    minor = (xyz[:,0]*np.sin(phi)+xyz[:,1]*np.cos(phi))*np.cos(INC)+xyz[:,2]*np.sin(INC)
    result = xyz.copy()
    result[:,0] = major*np.sin(PA)-minor*np.cos(PA)
    result[:,1] = major*np.cos(PA)+minor*np.sin(PA)
    return result


def observational():
    paths = [DATA/f'ngc5194_{line}.fits' for line in ('tco10','c18o10')]
    headers = [fits.getheader(path) for path in paths]
    reference = celestial_wcs(headers[1])
    yy, xx = np.indices((headers[1]['NAXIS2'],headers[1]['NAXIS1']))
    ra, dec = reference.pixel_to_world_values(xx,yy)
    east, north = offsets(ra,dec)
    major = east*np.sin(PA)+north*np.cos(PA)
    minor = -east*np.cos(PA)+north*np.sin(PA)
    radius = np.hypot(major,minor/np.cos(INC))/1000.
    cubes, supports, velocities = [],[],[]
    for path, header in zip(paths,headers):
        assert header['BUNIT'].strip().upper() == 'K'
        assert header['CTYPE3'].upper() == 'VELO-LSR' and header['CUNIT3'].upper() == 'M/S'
        cube = np.asarray(fits.getdata(path),float)
        assert cube.ndim == 3 and np.isclose(header['BMAJ'],header['BMIN'])
        v = (header['CRVAL3']+(np.arange(len(cube))+1-header['CRPIX3'])*header['CDELT3'])/1000.
        used = ((v>=200)&(v<=800)) | ((v>=-200)&(v<=100)) | ((v>=900)&(v<=1150))
        valid = np.isfinite(cube[used]).all(axis=0)
        off = ((v>=-200)&(v<=100))|((v>=900)&(v<=1150))
        valid &= np.nanstd(cube[off],axis=0)>0
        native = header['BMAJ']*3600
        assert native <= BEAM_ARCSEC
        spatial_wcs = celestial_wcs(header)
        pixels = proj_plane_pixel_scales(spatial_wcs)*3600
        sigma = np.sqrt(BEAM_ARCSEC**2-native**2)/np.sqrt(8*np.log(2))/pixels
        coverage = gaussian_filter(valid.astype(float),sigma=sigma[::-1],mode='constant',cval=0.,truncate=4.)
        smoothed = gaussian_filter(np.where(valid[None]&np.isfinite(cube),cube,0.),sigma=(0,*sigma[::-1]),mode='constant',cval=0.,truncate=4.)
        sx,sy = spatial_wcs.world_to_pixel_values(ra,dec)
        support = map_coordinates(coverage,[sy,sx],order=1,mode='constant',cval=0.) >= .999
        sampled = np.stack([map_coordinates(image,[sy,sx],order=1,mode='constant',cval=0.) for image in smoothed])
        cubes.append(sampled);supports.append(support);velocities.append(v)
    np.testing.assert_allclose(velocities[0],velocities[1],rtol=0,atol=1e-9)
    v = velocities[0]
    valid = supports[0]&supports[1]
    regions = np.array([valid&(radius>=lo)&(radius<hi) for lo,hi in REGIONS])
    counts = regions.sum(axis=(1,2))
    assert (counts>10).all()
    spectrum = np.stack([[cube[:,mask].mean(axis=1) for mask in regions] for cube in cubes],axis=2)
    # spectrum[aperture,channel,line]. No rare-line S/N or positive-flux cut.
    on = (v>=200)&(v<=800)
    off = ((v>=-200)&(v<=100))|((v>=900)&(v<=1150))
    weight, design = baseline_weights(v,on,off)
    intensity = np.einsum('avl,v->al',spectrum,weight)
    beta = np.einsum('ij,ajl->ail',np.linalg.pinv(design[off]),spectrum[:,off])
    residual = spectrum-np.einsum('vi,ail->avl',design,beta)
    rng = np.random.default_rng(SEED)
    noise = {}
    for length in (1,4,8):
        starts = np.array([j for j in range(len(v)-length+1) if off[j:j+length].all()])
        assert len(starts)>30
        chosen = rng.choice(starts,size=(BOOTSTRAPS,int(np.ceil(len(v)/length))))
        indices = (chosen[:,:,None]+np.arange(length)).reshape(BOOTSTRAPS,-1)[:,:len(v)]
        samples = residual[:,indices,:]
        # Applying the same baseline-integral weights refits each synthetic baseline.
        noise[str(length)] = np.einsum('abvl,v->bal',samples,weight)
    rows = []
    for j,(lo,hi) in enumerate(REGIONS):
        boot = {}
        for key,variates in noise.items():
            covariance = np.cov(variates[:,j,:],rowvar=False)
            boot[key] = dict(covariance=covariance.tolist(),line_standard_errors=np.sqrt(np.diag(covariance)).tolist(),
                R_13_18_Fieller=fieller(*intensity[j],covariance))
        rows.append(dict(region_kpc=[lo,hi],pixels=int(counts[j]),
            spatial_coverage_fraction=float(counts[j]/np.sum((radius>=lo)&(radius<hi))),
            mean_W13_W18_K_km_s=intensity[j].tolist(),noise_by_block_length=boot,
            note='No flux/SNR cut. Spatially correlated noise retained by first averaging aperture spectra. Off-line moving-block bootstrap diagnoses channel correlation;does not include calibration/beam/baseline-model systematics.'))
    save('observational_linear_profiles.json',dict(rows=rows,distance_Mpc=8.58,inclination_deg=22,PA_deg=173,
        center_RA_Dec_deg=list(CENTER),beam_arcsec=BEAM_ARCSEC,
        line_window_LSR_km_s=[200,800],baseline_windows_LSR_km_s=[[-200,100],[900,1150]],
        estimator='Ratio of unweighted aperture mean integrated intensities after off-line affine baseline fit. Native cubes independently smoothed to33arcsec;common >=.999 beam coverage,positive off-line noise,but no molecular-line detection cut.',
        comparison_limits='Not the SWAN median statistic or published CLAWSCO-prior moment mask. Broad-window completeness and affine-baseline adequacy are assumptions,not independently established. Different galaxy benchmark,not a fit or proof of physical realism.'))
    np.savez_compressed(ROOT/'observational_spectra.npz',velocity=v,spectrum=spectrum,baseline_residual=residual,
        integration_weights=weight,regions=regions,east_pc=east,north_pc=north,counts=counts,
        noise_block1=noise['1'],noise_block4=noise['4'],noise_block8=noise['8'])
    return rows,regions,east,north


def initialize_projection():
    global WEIGHTS,PROJECT
    sys.path.insert(0,str(ISO/'highres_snapshot563_lookup_v11/scripts'))
    sys.path.insert(0,str(ISO/'chemTable_v4_full_direct/scripts'))
    import process_snapshot563_lookup_v11 as production
    PROJECT = production.project_surface
    WEIGHTS = np.load(ROOT/'mean_adjoint.npy',mmap_mode='r')


def one_projection(task):
    index,xyz,h = task
    result = []
    for rotation in ROTATIONS:
        transformed = rotate_project(np.asarray(xyz)[None],rotation)
        field = PROJECT(transformed,np.array([h]),np.ones(1),30000.,1500).ravel()
        nz = np.flatnonzero(field)
        assert (field[nz]>=0).all()
        result.append(WEIGHTS.reshape(len(REGIONS),-1)[:,nz]@field[nz])
    return index,np.array(result)


def geometry(regions,east,north):
    coordinates = np.column_stack(((east.ravel()+15000)/20-.5,(north.ravel()+15000)/20-.5))
    assert ((coordinates>=0)&(coordinates<1500)).all()
    sigma = BEAM_ARCSEC/206264.80624709636*DISTANCE_PC/np.sqrt(8*np.log(2))/20
    weights = np.empty((len(REGIONS),1500,1500))
    for j,mask in enumerate(regions):
        weights[j] = gaussian_filter(splat(mask.ravel()/mask.sum(),coordinates,(1500,1500)),sigma,
                                     mode='constant',cval=0.,truncate=4.)
    np.save(ROOT/'mean_adjoint.npy',weights)
    with h5py.File(ISO/'sigmaNT_fullparent_20261124/sample.h5') as sample:
        ids = sample['global/parent_row'][:]
        particle = sample['global/particle_id'][:]
        metadata={key:sample['global/'+key][:] for key in ('mass','nuclei','actual')}
    with h5py.File(ISO/'x8_bounded_reference_20261101/sample.h5') as parent:
        np.testing.assert_array_equal(parent['sample/particle_id'][:][ids],particle)
        for key,expected in metadata.items():
            np.testing.assert_array_equal(parent['sample/'+key][:][ids],expected)
        xyz,h = parent['sample/xyz'][:][ids],parent['sample/h'][:][ids]
    initialize_projection()
    maximum=0.
    for i in (0,len(h)//2,len(h)-1):
        for degrees in ROTATIONS:
            field=PROJECT(rotate_project(xyz[i:i+1],degrees),h[i:i+1],np.ones(1),30000.,1500)
            smooth=gaussian_filter(field,sigma,mode='constant',cval=0.,truncate=4.)
            sampled=map_coordinates(smooth,coordinates.T,order=1,mode='nearest').reshape(east.shape)
            forward=np.array([sampled[mask].mean() for mask in regions])
            adjoint=weights.reshape(len(REGIONS),-1)@field.ravel()
            np.testing.assert_allclose(adjoint,forward,rtol=1e-11,atol=1e-20)
            maximum=max(maximum,float(np.max(abs(adjoint-forward))))
    save('projection_contract.json',dict(passed=True,real_particles=3,rotations=list(ROTATIONS),
        maximum_absolute_adjoint_error=maximum,cloud_integrations=0,
        method='Actual frozen SPH projection plus Gaussian beam and bilinear WCS sampling must match its adjoint aperture mean.'))
    result = np.full((2048,len(ROTATIONS),len(REGIONS)),np.nan)
    with ProcessPoolExecutor(max_workers=min(16,int(os.environ['PBS_NCPUS'])),
            mp_context=multiprocessing.get_context('spawn'),initializer=initialize_projection) as pool:
        for i,value in pool.map(one_projection,[(i,xyz[i],float(h[i])) for i in range(2048)],chunksize=4):
            result[i]=value
    assert np.isfinite(result).all() and (result>=0).all()
    np.savez_compressed(ROOT/'geometry.npz',kernel=result,parent_rows=ids,particle_ids=particle,
                         selected_xyz_pc=xyz,selected_h_pc=h,rotations=np.array(ROTATIONS))
    return result


def model_profiles(kernel):
    with np.load(ISO/'sigmaNT_fullparent_20261124/population_sigma.npz') as data:
        clump,good = data['values'][:2048].copy(),data['qualified'][:2048].copy()
    with np.load(ISO/'derived_cache_population_20261120/population_diagnostic.npz') as data:
        no = data['audit_values'].reshape(4096,2,5,27)[:2048,0].copy()
        nogood = data['audit_inclusion_mask'].reshape(4096,2,5)[:2048,0].copy()
    mask = good[:,:,0].all(axis=1)&nogood[:,0]
    values = np.concatenate((clump,no[:,None]),axis=1)
    with h5py.File(ISO/'sigmaNT_fullparent_20261124/sample.h5') as sample:
        group = sample['global']
        proxy = {key:group[key][:] for key in ('nuclei','mass','pi','stratum','population','sfr_kernel')}
    proxy['kernel']=kernel
    survey = Survey(proxy,values)
    rows = []
    for rotation,degrees in enumerate(ROTATIONS):
        for model,label in enumerate(('clump_sigma1','clump_sigma2','clump_sigma4','no_clump_sigma2')):
            bundle = survey.bundle(model,0,mask,op=rotation)
            for j,region in enumerate(REGIONS):
                means = [survey.interval(bundle['line'][j,line]*conversion(NU[line]),
                    bundle['line_score'][:,j,line]*conversion(NU[line])) for line in (1,2)]
                ratio = survey.interval(bundle['point'][j]+3*np.log10(NU[2]/NU[1]),bundle['score'][:,j])
                massw = survey.mass*kernel[:,rotation,j]
                rows.append(dict(rotation_deg=degrees,model=label,region_kpc=list(region),
                    common_qualified_draws=int(mask.sum()),mean_W13_W18_K_km_s=means,
                    log_R_13_18=ratio,unknown_or_unmatched_mass_fraction=float(massw@(~mask)/massw.sum()),
                    note='Matched native/three-dispersion/no-clump success mask. Original2048-draw probability weights and FPC. Nominal first-stage intervals;unknown light/model error excluded. No surrogate or pixel-statistic prediction.'))
    save('model_linear_profiles.json',dict(rows=rows,beam_arcsec=BEAM_ARCSEC,beam_pc=BEAM_ARCSEC/206264.80624709636*DISTANCE_PC,
        mean_kernel='Exact frozen particle surface projection,Gaussian33arcsec beam,then same WCS/finite-coverage footprint and unweighted aperture mean as observations. Two predeclared simulated position angles are not selected for agreement.',
        transfer_limits='Particle emission isotropic as assumed by existing DESPOTIC luminosity projection;no intercloud absorption or new inclination-dependent LVG solve. Full escaped luminosity compared with broad observed velocity-window integral;window completeness not demonstrated by this model.',
        interpretation='A MilkyWay-like simulated disc is not a realization of M51. Matching beam/aperture/linear estimator alone does not match gas distribution,stellar potential,metallicity or starformation history. No physical-fiducial promotion or calibration to M51.'))
    return rows


def main():
    assert int(os.environ.get('PBS_NCPUS','0'))>0
    manifest=json.loads((ROOT/'manifest.json').read_text())
    for path,digest in manifest['hashes'].items():assert sha(path)==digest,path
    for path,identity in manifest['large_inputs'].items():
        stat=Path(path).stat();assert [stat.st_size,stat.st_mtime_ns]==identity,path
    observed,regions,east,north=observational()
    kernel=geometry(regions,east,north)
    model=model_profiles(kernel)
    from benchmark_figures import draw
    draw(observed,model)
    paths=[ROOT/name for name in ('observational_linear_profiles.json','observational_spectra.npz',
        'geometry.npz','model_linear_profiles.json','projection_contract.json')]+[*ROOT.glob('*.png'),*ROOT.glob('*.pdf')]
    save('review.json',dict(complete=True,manifest_sha256=sha(ROOT/'manifest.json'),
        output_hashes={str(p):sha(p) for p in paths},cloud_integrations=0,surrogate_training=False,
        scientific_observational_agreement_approved=False,production_approved=False))
    print('Independent linear-aperture CLAWS benchmark complete;no physical-model fit.',flush=True)


if __name__=='__main__':main()
