"""Disk comparison with actual inner-radius cuts and preserved spectral estimator."""
import json
import os
import sys
from pathlib import Path
import h5py
import numpy as np
from astropy.io import fits
from astropy.wcs.utils import proj_plane_pixel_scales
from scipy.ndimage import gaussian_filter, map_coordinates
from geometry_engine import ROOT, ISO, REGIONS, ROTATIONS, BEAM_ARCSEC, sha, save
import geometry_engine as geometry
SOURCE=ISO/'paws_CO12_benchmark_20261124'
BENCH=ROOT
sys.path.append(str(ISO/'paws_CO12_benchmark_20261124'))
sys.path.append(str(ISO/'observational_adequacy_audit_20261124'))
from paws_headers import velocity_lsr, sky_wcs
from fits_wcs import celestial_wcs
from audit import interval, log_ratio
from benchmark import fieller
from physical_units import NU, conversion
MODELS=('clump_sigma1','clump_sigma2','clump_sigma4','no_clump_sigma2')
WINDOWS=((300.,680.),(320.,660.),(350.,650.))
SEED=20261124012
X_CO=2e20
H2_SURFACE_PER_W=2*1.6735575e-24*X_CO*3.0856775814913673e18**2/1.98847e33


def weights(velocity,window,degree):
    on=(velocity>=window[0])&(velocity<=window[1])
    off=((velocity>=180)&(velocity<300))|((velocity>680)&(velocity<=760))
    assert not (on&off).any() and off.sum()>=20 and on.sum()>20
    t=(velocity-471.3)/300.
    design=np.column_stack([t**j for j in range(degree+1)])
    assert np.linalg.matrix_rank(design[off])==degree+1
    w=on.astype(float)
    w[off]-=design[on].sum(axis=0)@np.linalg.pinv(design[off])
    dv=abs(float(np.median(np.diff(velocity))))
    np.testing.assert_allclose(np.diff(velocity),np.diff(velocity)[0],rtol=0.,atol=1e-10)
    return w*dv,design,off

def get_spectra():
    path=SOURCE/'data/paws-30m-12co10-23as-cube.fits.gz'
    h=fits.getheader(path)
    assert h['BUNIT'].strip()=='K (Tmb)' and h['LINE'].strip()=='12co-1-0'
    cube=np.asarray(fits.getdata(path),float)
    assert cube.shape==(1,h['NAXIS3'],h['NAXIS2'],h['NAXIS1'])
    cube=cube[0]
    v=velocity_lsr(h)
    used=(v>=180)&(v<=760)
    valid=np.isfinite(cube[used]).all(axis=0)
    native=h['BMAJ']*3600.
    assert np.isclose(h['BMAJ'],h['BMIN']) and native<=BEAM_ARCSEC
    wcs=sky_wcs(h)
    sigma=np.sqrt(BEAM_ARCSEC**2-native**2)/np.sqrt(8*np.log(2))/(proj_plane_pixel_scales(wcs)*3600.)
    coverage=gaussian_filter(valid.astype(float),sigma[::-1],mode='constant',cval=0.,truncate=4.)
    smoothed=gaussian_filter(np.where(valid[None]&np.isfinite(cube),cube,0.),sigma=(0,*sigma[::-1]),mode='constant',cval=0.,truncate=4.)
    reference=fits.getheader(ISO/'observational_benchmark_20261124/data/ngc5194_c18o10.fits')
    yy,xx=np.indices((reference['NAXIS2'],reference['NAXIS1']))
    ra,dec=celestial_wcs(reference).pixel_to_world_values(xx,yy)
    sx,sy=wcs.world_to_pixel_values(ra,dec)
    support=map_coordinates(coverage,[sy,sx],order=1,mode='constant',cval=0.)>=.999
    with np.load(BENCH/'observational_spectra.npz') as saved:
        regions=saved['regions'].copy();rare=saved['spectrum'].copy();v_rare=saved['velocity'].copy()
    coverage_rows=[]
    for region,mask in zip(REGIONS,regions):
        coverage_rows.append(dict(region_kpc=list(region),original_pixels=int(mask.sum()),
            PAWS_common_support_pixels=int((mask&support).sum())))
    save('spatial_support_gate.json',dict(rows=coverage_rows,
        passed=bool(np.all(support[regions.any(axis=0)])),
        policy='Saved model kernels and CLAWS spectra may be reused only if every original aperture pixel also has >=.999PAWS beam support. Otherwise stop before comparing changed footprints.'))
    assert np.all(support[regions.any(axis=0)]),'PAWS footprint changes original apertures;new geometry required'
    sampled=np.stack([map_coordinates(image,[sy,sx],order=1,mode='constant',cval=0.) for image in smoothed])
    spectrum=np.stack([sampled[:,mask].mean(axis=1) for mask in regions])[:,:,None]
    assert np.isfinite(spectrum).all() and np.isfinite(rare).all()
    np.savez_compressed(ROOT/'three_line_spectra.npz',velocity_CO12=v,spectrum_CO12=spectrum,
        velocity_rare=v_rare,spectrum_rare=rare,regions=regions)
    save('CO12_spectral_convention.json',dict(header_frequency_Hz=h['ALTRVAL'],
        laboratory_frequency_Hz=float(NU[0]),LSR_radio_velocity_at_reference_km_s=float(299792.458*(1-h['ALTRVAL']/NU[0])),
        channel_range_km_s=[float(v.min()),float(v.max())],channel_width_km_s=float(np.median(np.diff(v))),
        method='Reconstruct frequency from ALTRVAL/ALTRPIX and legacy relative VRAD. Re-express with laboratory115271201800Hz radio velocity;no brightness scaling or hand alignment to rare-line peaks.',
        physical_reference='PAWS survey paper reports tuning115.090GHz atLSR471.3km/s;reconstructed reference471.252km/s agrees with that rounded specification.',
        finite_window_limit='Native band174..768km/s cannot support previous[-200,100]/[900,1150]baseline windows. New matched three-line windows and in-band line-free choices are a separate sensitivity design,not retroactive validation of the previous broad estimator.'))
    return v,spectrum,v_rare,rare

def observed_profiles(v,spectrum,v_rare,rare):
    rows=[];joint=[]
    for window in WINDOWS:
        for degree in (0,1,2):
            points=[];noises=[]
            for dataset,(axis,data) in enumerate(((v,spectrum),(v_rare,rare))):
                w,design,off=weights(axis,window,degree)
                point=np.einsum('avl,v->al',data,w)
                beta=np.einsum('ij,ajl->ail',np.linalg.pinv(design[off]),data[:,off])
                residual=data-np.einsum('vi,ail->avl',design,beta)
                points.append(point)
                rng=np.random.default_rng(SEED+dataset)
                noise={}
                for length in (1,4,8):
                    starts=np.array([j for j in range(len(axis)-length+1) if off[j:j+length].all()])
                    assert len(starts)>10
                    selected=rng.choice(starts,size=(2000,int(np.ceil(len(axis)/length))))
                    indices=(selected[:,:,None]+np.arange(length)).reshape(2000,-1)[:,:len(axis)]
                    noise[str(length)]=np.einsum('abvl,v->bal',residual[:,indices,:],w)
                noises.append(noise)
            means=np.concatenate(points,axis=1)
            for key in ('1','4','8'):
                # Preserve the covariance of nested apertures; these are not
                # independent radial measurements. Cross-survey noise is zero.
                co=noises[0][key][:,:,0]
                rare_noise=noises[1][key].reshape(2000,-1)
                covariance=np.zeros((len(REGIONS)*3,len(REGIONS)*3))
                co_indices=np.arange(len(REGIONS))*3
                rare_indices=np.array([[j*3+1,j*3+2] for j in range(len(REGIONS))]).ravel()
                covariance[np.ix_(co_indices,co_indices)]=np.cov(co,rowvar=False)
                covariance[np.ix_(rare_indices,rare_indices)]=np.cov(rare_noise,rowvar=False)
                joint.append(dict(line_window_km_s=list(window),baseline_degree=degree,
                    block_length=int(key),covariance=covariance.tolist()))
            for j,region in enumerate(REGIONS):
                uncertainties={}
                for key in ('1','4','8'):
                    # Different observing programmes: no measured cross-survey
                    # noise covariance. Preserve CLAWS13/18 covariance;assume
                    # zero PAWS-CLAWS noise covariance,not calibration covariance.
                    noise=np.concatenate([noises[0][key][:,j],noises[1][key][:,j]],axis=1)
                    cov=np.zeros((3,3));cov[0,0]=np.var(noise[:,0],ddof=1)
                    cov[1:,1:]=np.cov(noise[:,1:],rowvar=False)
                    ratio={}
                    for name,a,b in (('CO12_to_13',0,1),('CO12_to_18',0,2),('CO13_to_18',1,2)):
                        ratio[name]=fieller(means[j,a],means[j,b],cov[np.ix_([a,b],[a,b])])
                    uncertainties[key]=dict(covariance=cov.tolist(),line_standard_errors=np.sqrt(np.diag(cov)).tolist(),ratios=ratio)
                rows.append(dict(region_kpc=list(region),line_window_km_s=list(window),baseline_degree=degree,
                    declared_reference=window==WINDOWS[0] and degree==1,
                    mean_W_CO12_CO13_C18O_K_km_s=means[j].tolist(),noise_by_block_length=uncertainties,
                    CO_inferred_H2_surface_Msun_pc2_given_XCO=float(means[j,0]*H2_SURFACE_PER_W)))
    save('observed_three_line_profiles.json',dict(rows=rows,
        beam_arcsec=BEAM_ARCSEC,baseline_windows_LSR_km_s=[[180,300],[680,760]],
        choices='All9 post-inspection spectral configurations retained in each aperture. No rare-line SNR/sign cuts. Reference300..680km/s plusaffine baseline declared before reducing newCO12 data,not selected foragreement.',
        noise='Aperture-averaged moving-block residual bootstrap,2000draws,blocks1/4/8native channels.13/18 empirical noise covariance retained. Cross-survey PAWS-CLAWS noise covariance assumedzero;cross-calibration covariance unmeasured and excluded. Fieller denominator failures remain unbounded.',
        H2_convention=dict(X_CO_cm2_per_K_km_s=X_CO,H2_only_Msun_pc2_per_W=H2_SURFACE_PER_W,
            interpretation='ConditionalCO-based estimate,NOT an independentH2 measurement or validation ofalphaCO. Does not includeHe or inclination correction;projected surface density matches model sky projection.'),
        limits='Different galaxy benchmark;same observable does not match gasdistribution/history/metallicity. Model full escaped luminosity versus finite observed velocitywindow assumes window completeness,which is not demonstrated. No opacity or molecular-abundance inference directly from these line ratios.'))
    save('observed_nested_aperture_covariance.json',dict(rows=joint,
        order=[dict(region_kpc=list(region),line=line) for region in REGIONS for line in ('CO12','CO13','C18O')],
        scope='Nested apertures share pixels and bootstrap indices. Zero cross-survey noise assumption;calibration and spectral-choice uncertainty excluded.'))
    return rows


def covariance(scores,strata,population):
    result=np.zeros((scores.shape[1],scores.shape[1]))
    for h in np.unique(strata):
        x=scores[strata==h];m=len(x);n=int(population[h])
        assert 0<m<=n and (m>=2 or m==n)
        if m<n:
            centered=x-x.mean(axis=0)
            result+=m*(1-m/n)/(m-1)*(centered.T@centered)
    return result


def model_profiles(kernel):
    with h5py.File(ISO/'sigmaNT_fullparent_20261124/sample.h5') as f:
        g=f['global']
        nuclei,pi,strata,population,mass,raw=[g[k][:] for k in ('nuclei','pi','stratum','population','mass','actual')]
        with np.load(ROOT/'geometry.npz') as projected:
            np.testing.assert_array_equal(g['parent_row'][:],projected['parent_rows'])
            # A post-convolution aperture cut retains some central emission.
            from_center=np.hypot(projected['selected_xyz_pc'][:,0],projected['selected_xyz_pc'][:,1])<2000.
    with np.load(ISO/'sigmaNT_fullparent_20261124/population_sigma.npz') as f:
        clump,good=f['values'][:2048].copy(),f['qualified'][:2048].copy()
    with np.load(ISO/'derived_cache_population_20261120/population_diagnostic.npz') as f:
        no=f['audit_values'].reshape(4096,2,5,27)[:2048,0].copy()
        no_good=f['audit_inclusion_mask'].reshape(4096,2,5)[:2048,0].copy()
    mask=good[:,:,0].all(axis=1)&no_good[:,0]
    assert mask.sum()==1875
    values=np.concatenate([clump,no[:,None]],axis=1)
    previous=json.loads((SOURCE/'model_three_line_profiles.json').read_text())['rows']
    rows=[];checks=0;joint=[]
    for a,angle in enumerate(ROTATIONS):
        for m,label in enumerate(MODELS):
            state=np.where(mask[:,None],values[:,m,0],0.)
            assert np.isfinite(state).all()
            score_list=[]
            for j,region in enumerate(REGIONS):
                k=kernel[:,a,j]
                part=nuclei[:,None]/pi[:,None]*k[:,None]*state[:,6:9]*conversion(NU)
                means=[interval(part[:,l].sum(),part[:,l],strata,population) for l in range(3)]
                ratios={name:log_ratio(part[:,one],part[:,two],strata,population)
                    for name,one,two in (('CO12_to_13',0,1),('CO12_to_18',0,2),('CO13_to_18',1,2))}
                for one,two in ((0,1),(0,2),(1,2)):
                    score_list.append((part[:,one]/part[:,one].sum()-part[:,two]/part[:,two].sum())/np.log(10))
                if j in (0,4):
                    old=next(r for r in previous if r['model']==label and r['rotation_deg']==angle and r['region_kpc']==list(region))
                    for current,prior in [*zip(means,old['mean_W_CO12_CO13_C18O']),*[(ratios[key],old['log_ratios'][key]) for key in ratios]]:
                        for key in ('point','standard_error','interval_95'):
                            np.testing.assert_allclose(current[key],prior[key],rtol=5e-10,atol=1e-12)
                        checks+=1
                gas=mass/pi*k
                h2=gas*.76*2*state[:,2]
                elements=(nuclei/pi*k)@np.where(mask[:,None],raw[:,3:7],0.)
                rows.append(dict(model=label,rotation_deg=angle,region_kpc=list(region),
                    mean_W_CO12_CO13_C18O=means,log_ratios=ratios,
                    log_R_molecular=log_ratio(nuclei/pi*k*state[:,4],nuclei/pi*k*state[:,5],strata,population),
                    R_availability=float(elements[1]/elements[0]*elements[2]/elements[3]),
                    known_H2_Sigma_Msun_pc2=interval(h2.sum(),h2,strata,population),
                    unqualified_or_unmatched_gas_mass_fraction=float(gas@(~mask)/gas.sum()),
                    known_line_fraction_from_true_R_lt_2_kpc=(part[from_center].sum(axis=0)/part.sum(axis=0)).tolist()))
            joint.append(dict(model=label,rotation_deg=angle,
                log_ratio_covariance=covariance(np.stack(score_list,axis=1),strata,population).tolist()))
    assert checks==96
    save('model_three_line_profiles.json',dict(rows=rows,replay_estimates=checks,common_qualified_draws=int(mask.sum()),
        scope='GLOBAL2048 original probability frame,common1875Full states across all4 variants. Originalpi/FPC andtwo frozen orientations. Unknownlight andphysicalerrors excluded;first-stage normalintervals provisional. Centralorigin fraction is a model-onlybeam-mixingdiagnostic,not an observationalcorrection.'))
    save('model_nested_aperture_covariance.json',dict(rows=joint,
        order=[dict(region_kpc=list(region),log_ratio=key) for region in REGIONS for key in ('CO12_to_13','CO12_to_18','CO13_to_18')]))
    return rows


def replay_observations(observed):
    old=json.loads((SOURCE/'observed_three_line_profiles.json').read_text())['rows']
    checks=0
    for row in observed:
        if row['region_kpc'] not in ([.5,6.],[4.,6.]):
            continue
        prior=next(r for r in old if all(r[key]==row[key] for key in ('region_kpc','line_window_km_s','baseline_degree')))
        np.testing.assert_allclose(row['mean_W_CO12_CO13_C18O_K_km_s'],prior['mean_W_CO12_CO13_C18O_K_km_s'],rtol=1e-11,atol=1e-13)
        for key in ('1','4','8'):
            np.testing.assert_allclose(row['noise_by_block_length'][key]['covariance'],prior['noise_by_block_length'][key]['covariance'],rtol=1e-10,atol=1e-13)
            for name,value in row['noise_by_block_length'][key]['ratios'].items():
                ref=prior['noise_by_block_length'][key]['ratios'][name]
                assert value['bounded']==ref['bounded']
                if value['bounded']:
                    np.testing.assert_allclose(value['interval_95'],ref['interval_95'],rtol=1e-9,atol=1e-10)
            checks+=1
    assert checks==54
    save('observation_replay.json',dict(checks=checks,apertures=[[.5,6.],[4.,6.]],
        all9_spectral_configurations_and3_block_lengths_preserved=True))


def main():
    assert int(os.environ.get('PBS_NCPUS','0'))>0
    manifest=json.loads((ROOT/'manifest.json').read_text())
    for path,digest in manifest['hashes'].items():
        assert sha(path)==digest,path
    for path,identity in manifest['large_inputs'].items():
        stat=Path(path).stat()
        assert [stat.st_size,stat.st_mtime_ns]==identity,path
    regions,east,north=geometry.observational()
    kernel=geometry.geometry(regions,east,north)
    with np.load(ISO/'observational_benchmark_wcsfix_20261124/geometry.npz') as old:
        np.testing.assert_allclose(kernel[:,:,0],old['kernel'][:,:,3],rtol=1e-11,atol=1e-22)
        np.testing.assert_allclose(kernel[:,:,4],old['kernel'][:,:,2],rtol=1e-11,atol=1e-22)
    observed=observed_profiles(*get_spectra())
    replay_observations(observed)
    models=model_profiles(kernel)
    from disk_figures import draw
    draw(observed,models)
    names=('aperture_support.json','observational_spectra.npz','geometry.npz','projection_contract.json',
        'spatial_support_gate.json','three_line_spectra.npz','CO12_spectral_convention.json',
        'observed_three_line_profiles.json','model_three_line_profiles.json','observation_replay.json',
        'observed_nested_aperture_covariance.json','model_nested_aperture_covariance.json')
    paths=[ROOT/name for name in names]+[*ROOT.glob('*.png'),*ROOT.glob('*.pdf')]
    save('review.json',dict(complete=True,manifest_sha256=sha(ROOT/'manifest.json'),
        output_hashes={str(p):sha(p) for p in paths},cloud_integrations=0,surrogate_training=False,
        observational_adequacy_approved=False,production_approved=False))
    print('Disk comparison and inner-boundary sensitivity complete;no chemistry or tuning.',flush=True)


if __name__=='__main__':main()
