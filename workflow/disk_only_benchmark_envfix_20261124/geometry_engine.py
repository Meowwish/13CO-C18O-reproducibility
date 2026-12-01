"""Isolated disk-aperture geometry; exact frozen projection, no chemistry solves."""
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
from scipy.ndimage import gaussian_filter, map_coordinates
ROOT=Path(__file__).resolve().parent
ISO=ROOT.parent
DATA=ISO/'observational_benchmark_20261124/data'
sys.path.append(str(ISO/'observational_benchmark_wcsfix_20261124'))
from fits_wcs import celestial_wcs
from projection_math import splat
DISTANCE_PC=8.58e6
INC=np.deg2rad(22.)
PA=np.deg2rad(173.)
CENTER=(202.46958333333333,47.19527777777778)
BEAM_ARCSEC=33.
REGIONS=((.5,6.),(1.,6.),(2.,6.),(3.,6.),(4.,6.))
ROTATIONS=(0.,90.)
WEIGHTS=None
PROJECT=None


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def save(name, value):
    (ROOT / name).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n')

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
    np.savez_compressed(ROOT/'observational_spectra.npz',velocity=v,spectrum=spectrum,
        regions=regions,east_pc=east,north_pc=north,counts=counts)
    save('aperture_support.json',dict(regions_kpc=REGIONS,counts=counts.tolist(),
        coverage_fraction=[float(mask.sum()/((radius>=lo)&(radius<hi)).sum())
            for mask,(lo,hi) in zip(regions,REGIONS)],
        no_rare_line_SNR_or_sign_cut=True))
    with np.load(ISO/'observational_benchmark_wcsfix_20261124/observational_spectra.npz') as old:
        for new,prior in ((0,3),(4,2)):
            np.testing.assert_array_equal(regions[new],old['regions'][prior])
            np.testing.assert_allclose(spectrum[new],old['spectrum'][prior],rtol=1e-12,atol=1e-14)
    return regions,east,north
