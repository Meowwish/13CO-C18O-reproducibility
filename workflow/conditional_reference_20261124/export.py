"""PBS-only five-branch direct-reference products for manuscript reconstruction."""
import hashlib
import json
import os
from pathlib import Path
import sys
import h5py
import numpy as np

ROOT=Path(__file__).resolve().parent
ISO=ROOT.parent
SOURCE=ISO/'sigmaNT_fullparent_20261124'
ASSESS=ISO/'sigmaNT_fullparent_assessment_20261124'
sys.path.insert(0,str(ASSESS))
from stats_core import Survey,coefficients,difference,estimate,REGIONS,OFFSET
from physical_units import lattice,NU,conversion

BRANCHES=('Full','Source_removed','Actual_exchange_off','Uniform_exchange_on','Uniform_exchange_off')
EFFECTS={'remove_old_population':(1,0),'exchange_actual':(0,2),
         'exchange_uniform':(3,4),'actual_minus_uniform_on':(0,3),'actual_minus_uniform_off':(2,4)}


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def save(name,value):
    (ROOT/name).write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')


def covariance(survey,scores):
    result=np.zeros((scores.shape[1],scores.shape[1]))
    for h in np.unique(survey.strata):
        x=scores[survey.strata==h]
        m,n=len(x),int(survey.population[h])
        assert 0<m<=n and (m>=2 or m==n)
        if m<n:
            centered=x-x.mean(axis=0)
            result+=m*(1-m/n)/(m-1)*centered.T@centered
    return result


def scalar_log_ratio(survey,a,b):
    aa,bb=a.sum(),b.sum()
    if not np.isfinite([aa,bb]).all() or min(aa,bb)<=0:
        return survey.interval(np.nan,np.zeros(survey.n))
    return survey.interval(np.log10(aa/bb),(a/aa-b/bb)/np.log(10))


def linearized_log(survey,total,contributions,signs):
    if not np.isfinite(total).all() or not (total>0).all():
        return survey.interval(np.nan,np.zeros(survey.n))
    return survey.interval(signs@np.log10(total),(contributions/total)@signs/np.log(10))


def lattice_counts():
    r=np.hypot(*lattice().T)
    masks=[(r>=j)&(r<j+1) for j in range(15)]
    masks += [(r>=1)&(r<8),(r>=8)&(r<15),r<15,np.ones(len(r),bool)]
    return np.array([m.sum() for m in masks])


def nominal_direction(result):
    if result['interval_95'] is None:return 'undefined'
    lo,hi=result['interval_95']
    return 'nominal_positive' if lo>0 else 'nominal_negative' if hi<0 else 'includes_zero'


def main():
    assert int(os.environ.get('PBS_NCPUS','0'))>0
    manifest=json.loads((ROOT/'manifest.json').read_text())
    for path,digest in manifest['hashes'].items():assert sha(path)==digest,path
    with np.load(SOURCE/'population_sigma.npz') as f:
        native=f['values'][:,1].copy();good=f['qualified'][:,1].copy()
        all_good=f['qualified'].copy();cases=f['original_cases'].copy()
    with np.load(ISO/'derived_cache_population_20261120/population_diagnostic.npz') as f:
        np.testing.assert_array_equal(native,f['audit_values'][cases])
        np.testing.assert_array_equal(good,f['audit_inclusion_mask'][cases])
    golden=json.loads((ASSESS/'common_operator.json').read_text())['profiles']
    coefs=coefficients()
    counts=lattice_counts();cell_pc2=.0625**2*np.sqrt(3)/2*1e6
    profiles=[];controls=[];slopes=[];sfr=[];sfr_effects=[];adjacent=[];exposures=[];covariances={}
    replay_count=0;max_replay_error=0.;identity={}
    with h5py.File(SOURCE/'sample.h5') as handle:
        for cohort,offset in (('global',0),('outer',2048)):
            group=handle[cohort];sl=slice(offset,offset+2048)
            assert int(group.attrs['offset'])==offset
            np.testing.assert_array_equal(cases[sl],10*np.arange(offset,offset+2048)[:,None]+5+np.arange(5))
            survey=Survey(group,native[sl,None])
            q=good[sl];common=q.all(axis=1)
            identity[cohort]=dict(draws=2048,strict_per_branch=q.sum(axis=0).tolist(),five_branch_common=int(common.sum()),
                parent_row_sha256=hashlib.sha256(group['parent_row'][:].tobytes()).hexdigest(),
                original_pi_preserved=True,particle_ID_is_not_primary_identity=True)
            # Replay existing sigma2 shared-operator profiles on their original
            # three-dispersion/two-branch domain before constructing a new domain.
            oldmask=np.take(all_good[sl],[0,4],axis=2).all(axis=(1,2))
            for b in (0,4):
                oldbundle=survey.bundle(0,b,oldmask,op=1)
                for j,region in enumerate(REGIONS):
                    previous=next(r for r in golden if r['cohort']==cohort and r['branch']==('Full' if b==0 else 'Uniform_off')
                        and r['sigma_km_s']==2 and r['region']==region)['log_R_W']
                    current=survey.interval(oldbundle['point'][j]+OFFSET,oldbundle['score'][:,j])
                    assert (current['point'] is None)==(previous['point'] is None)
                    if current['point'] is not None:
                        for k in ('point','standard_error','interval_95'):
                            np.testing.assert_allclose(current[k],previous[k],rtol=5e-11,atol=1e-12)
                    if current['point'] is not None:
                        max_replay_error=max(max_replay_error,abs(current['point']-previous['point']))
                    replay_count+=1
            bundles={b:survey.bundle(0,b,common,op=1) for b in range(5)}
            k=survey.spatial[:,1]
            mass=survey.mass[:,None]*k
            for j,region in enumerate(REGIONS):
                exposures.append(dict(cohort=cohort,region=region,
                    excluded_sampled_gas_mass_fraction=float(mass[:,j]@(~common)/mass[:,j].sum()) if mass[:,j].sum()>0 else None,
                    all_gas_Sigma_Msun_pc2=float(mass[:,j].sum()/counts[j]),
                    note='Excluded mass exposure is not a missing-emission bound. No inverse-success correction.'))
            outer_coefficient=np.zeros(19);dx=np.arange(8.5,15.)-11.5
            outer_coefficient[8:15]=dx/(dx@dx)
            for b,label in enumerate(BRANCHES):
                bundle=bundles[b]
                state=np.where(common[:,None],native[sl,b],0.)
                raw=group['slug' if b==1 else 'uniform' if b in (3,4) else 'actual'][:]
                element=survey.w[:,None,None]*k[:,:,None]*np.where(common[:,None],raw[:,3:7],0.)[:,None,:]
                h2=mass*(.76*2*state[:,2])[:,None]
                cov=covariance(survey,bundle['score'])
                np.testing.assert_allclose(np.diag(cov),[survey.interval(0.,bundle['score'][:,j])['standard_error']**2 for j in range(19)],rtol=1e-12,atol=1e-15)
                covariances[cohort+'/'+label]=dict(regions=list(REGIONS),log_R_W_covariance=cov.tolist())
                for j,region in enumerate(REGIONS):
                    elements=element[:,j].sum(axis=0)
                    availability=linearized_log(survey,elements,element[:,j],np.array([-1.,1.,1.,-1.]))
                    atom=scalar_log_ratio(survey,element[:,j,1],element[:,j,3])
                    mean_w=[survey.interval(bundle['line'][j,l]*conversion(NU[l])/counts[j],
                        bundle['line_score'][:,j,l]*conversion(NU[l])/counts[j]) for l in range(3)]
                    h2_total=h2[:,j].sum()
                    alpha=scalar_log_ratio(survey,h2[:,j],bundle['line_score'][:,j,0]*conversion(NU[0]))
                    profiles.append(dict(cohort=cohort,branch=label,region=region,domain='five_branch_common',
                        qualified_draws=int(common.sum()),operator=1,lattice_points=int(counts[j]),
                        primary_radial_range_kpc=[1,8] if cohort=='global' else [8,15],
                        log_R_W=survey.interval(bundle['point'][j]+OFFSET,bundle['score'][:,j]),
                        log_R_molecular=survey.interval(bundle['molecule'][j],bundle['molecule_score'][:,j]),
                        log_R_availability=availability,log_literal_elemental_13C_to_18O=atom,
                        mean_W_CO_13CO_C18O_K_km_s=mean_w,
                        known_H2_Sigma_Msun_pc2=float(h2_total/counts[j]),
                        alpha_CO_with_model_He=float(10**alpha['point']/.76) if alpha['point'] is not None else None,
                        lattice_quadrature_Lprime_CO_13CO_C18O=(bundle['line'][j]*conversion(NU)*cell_pc2).tolist()))
                for j in range(14):
                    result=survey.interval(bundle['point'][j+1]-bundle['point'][j],bundle['score'][:,j+1]-bundle['score'][:,j])
                    adjacent.append(dict(cohort=cohort,branch=label,annuli=[j,j+1],delta_log_R_W=result,
                        direction=nominal_direction(result),scope='All adjacent contrasts retained;pointwise provisional intervals,not familywise significant dip detections.'))
                if cohort=='outer':
                    result=estimate(survey,bundle,outer_coefficient)
                    slopes.append(dict(branch=label,outer_8_15_slope_dex_kpc=result,
                        direction=nominal_direction(result),domain='five_branch_common'))
                if cohort=='global':
                    sb=survey.bundle(0,b,common,kernel='sfr')
                    for (window,method),(coefficient,_) in coefs.items():
                        result=estimate(survey,sb,coefficient)
                        sfr.append(dict(branch=label,window_Myr=window,conditioning=method,
                            slope_dex_per_dex=result,direction=nominal_direction(result),domain='five_branch_common'))
            for effect,(one,two) in EFFECTS.items():
                paired=q[:,[one,two]].all(axis=1)
                for domain,mask in (('five_branch_common',common),('pair_qualified',paired)):
                    delta=difference(survey.bundle(0,one,mask,op=1),survey.bundle(0,two,mask,op=1))
                    for j,region in enumerate(REGIONS):
                        result=survey.interval(delta['point'][j],delta['score'][:,j])
                        controls.append(dict(cohort=cohort,effect=effect,region=region,domain=domain,
                            qualified_draws=int(mask.sum()),log_response=result,direction=nominal_direction(result),
                            percent_response=100*(10**result['point']-1) if result['point'] is not None else None,
                            percent_interval_95=[100*(10**x-1) for x in result['interval_95']] if result['interval_95'] else None))
                    if cohort=='global' and domain=='five_branch_common':
                        ds=difference(survey.bundle(0,one,mask,kernel='sfr'),survey.bundle(0,two,mask,kernel='sfr'))
                        for (window,method),(coefficient,_) in coefs.items():
                            sfr_effects.append(dict(effect=effect,window_Myr=window,conditioning=method,
                                slope_difference=estimate(survey,ds,coefficient)))
    assert replay_count==76 and len(profiles)==190 and len(controls)==380
    save('profiles.json',dict(rows=profiles,exposures=exposures,
        projection='Same unnormalized boundary operator1,125pc Gaussian,62.5pc hexagonal lattice for allfivebranches. GLOBALandOUTER probability frames remain separate.',
        domain='Same native-clump sigma2 five-branch qualified domain within each frame. Paired-control alternatives are incontrols.json;do not blend domains or attach three-sigma intervals tothismask.'))
    save('controls.json',dict(rows=controls,
        definitions={name:dict(numerator=BRANCHES[a],denominator=BRANCHES[b]) for name,(a,b) in EFFECTS.items()},
        uncertainty='Original pi andFPC,influence covariance preserved betweenbranches andbins. All intervals are provisional first-stage sampling summaries,not physical/unknown-light error bounds. Pair-qualified andfive-common domains differ;their difference is not a physical intervention.'))
    save('radial_covariance_and_shapes.json',dict(covariances=covariances,adjacent=adjacent,outer_slopes=slopes,
        familywise_correction=False,physical_and_unknown_light_errors_included=False))
    save('SFR_controls.json',dict(rows=sfr,paired_slope_differences=sfr_effects,
        scope='Same original125pc kernels,fixed SFR/NH covariates andfive-branch common qualified domain. Association,notcausation. NH coefficient significance andpaired coefficientchange aredifferent questions. No all-dispersion/four-control assertion.'))
    save('replay_and_identity.json',dict(native_states_bitwise_identical=True,native_masks_bitwise_identical=True,
        existing_shared_operator_estimates_replayed=replay_count,maximum_point_replay_error=max_replay_error,
        identities=identity,no_parent_frame_pooling=True,cloud_integrations=0))
    from reference_figures import draw
    draw(profiles,controls,slopes,sfr)
    export_table(profiles,controls)
    paths=[ROOT/name for name in ('profiles.json','controls.json','radial_covariance_and_shapes.json',
        'SFR_controls.json','replay_and_identity.json','main_results_table.tex')]+[*ROOT.glob('*.png'),*ROOT.glob('*.pdf')]
    save('review.json',dict(complete=True,manifest_sha256=sha(ROOT/'manifest.json'),output_hashes={str(p):sha(p) for p in paths},
        cloud_integrations=0,surrogate_training=False,production_approved=False,
        conditional_reference_export=True,manuscript_replacement_complete=False))
    print('Five-branch conditional reference exported;no model fitting or cloud integrations.',flush=True)


def export_table(profiles,controls):
    rows=[r for r in profiles if r['cohort']=='global' and r['region']=='full_field']
    text=[r'\begin{tabular}{lrrr}',r'\hline',r'State & $R_{\rm avail}$ & $R_{\rm mol}$ & $R_{13/18}$ \\',r'\hline']
    labels=('Full','Source removed','Actual, exchange off','Uniform, exchange on','Uniform, exchange off')
    for branch,label in zip(BRANCHES,labels):
        r=next(r for r in rows if r['branch']==branch)
        text.append(label+' & '+' & '.join(f"{10**r[k]['point']:.3f}" for k in ('log_R_availability','log_R_molecular','log_R_W'))+r' \\')
    text += [r'\hline',r'\end{tabular}',
        '% Conditional direct-reference ratios of projected sums on the same five-branch qualified domain.',
        '% Same boundary operator;full30kpc field;not the observational0.5-6kpc aperture or old surrogate.',
        '% Sampling intervals andpaired response covariance are inprofiles.json/controls.json;unknown light not bounded.']
    for effect in EFFECTS:
        r=next(r for r in controls if r['cohort']=='global' and r['region']=='full_field' and r['domain']=='five_branch_common' and r['effect']==effect)
        text.append(f"% {effect}: {r['percent_response']:.4f}percent;nominal95 {r['percent_interval_95']}")
    (ROOT/'main_results_table.tex').write_text('\n'.join(text)+'\n')


if __name__=='__main__':main()
