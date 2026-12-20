"""Post-review contrasts on fixed common domains. Descriptive, nominal FPC intervals."""
import argparse, json, os
from pathlib import Path
import numpy as np
import h5py

BR = ['Full','Source_removed','Actual_exchange_off','Uniform_exchange_on','Uniform_exchange_off']
REG = [f'annulus_{i}_{i+1}' for i in range(15)]+['inner_1_8','outer_8_15','disc_0_15','full_field']
FREQ = np.array([110201354300.,109782173400.])
def read(p):
    return json.loads(p.read_text())

def difference(a,b):
    return a[0]-b[0], a[1]-b[1]

def logsum(a):
    total = a.sum()
    assert total>0 and np.isfinite(a).all()
    return np.log10(total), a/(total*np.log(10))

def estimate(g):
    h, N = g['stratum'][:].astype(int), g['population'][:]
    m = np.bincount(h)[h]
    assert ((m>1)|(N[h]==m)).all() and (m<=N[h]).all()
    np.testing.assert_allclose(g['pi'][:],m/N[h],rtol=1e-7)
    factor = m*(1-m/N[h])/np.maximum(m-1,1)
    def interval(pair,percent=False):
        p,x = pair
        mean = np.bincount(h,weights=x)[h]/m
        se = np.sqrt(factor @ ((x-mean)**2))
        lo,hi = p-1.96*se,p+1.96*se
        r = dict(point=float(p),standard_error=float(se),interval_95=[float(lo),float(hi)])
        if percent:
            r.update(percent=float(100*np.expm1(p*np.log(10))),percent_interval_95=[float(100*np.expm1(t*np.log(10))) for t in (lo,hi)])
        return r
    return interval

def check(new,ref):
    for k in ('point','standard_error','interval_95'):
        np.testing.assert_allclose(new[k],ref[k],atol=5e-11,rtol=2e-9)

def native(work,res):
    ctrl = read(res/'native/controls.json')
    profiles = read(res/'native/profiles.json')['rows']
    slopes = read(res/'native/radial_covariance_and_shapes.json')['outer_slopes']
    answer={}
    with np.load(work/'sigmaNT_fullparent_20261124/population_sigma.npz') as f:
        v,ok = f['values'][:,1],f['qualified'][:,1].astype(bool)
    with h5py.File(work/'sigmaNT_fullparent_20261124/sample.h5') as h:
        for cohort,start,count in [('global',0,1904),('outer',2048,1911)]:
            g=h[cohort]
            interval=estimate(g)
            mask=ok[start:start+2048]
            common=mask.all(axis=1)
            assert common.sum()==count
            state=v[start:start+2048]
            w=g['nuclei'][:]/g['pi'][:]
            kernel=g['kernel'][:,1]
            out=dict(draws=2048,common=count,branches={},responses={},outer_minus_inner_exchange={},domain_max_pp={})
            answer[cohort]=out
            layers={}
            for b,name in enumerate(BR):
                raw=g[['actual','slug','actual','uniform','uniform'][b]][:]
                c=np.divide(raw[:,3],raw[:,4],out=np.full(len(w),np.nan),where=raw[:,4]>0)
                light=np.where(mask[:,b,None],state[:,b,7:9],0.)*w[:,None]
                assert np.isfinite(light).all()
                branch={}
                out['branches'][name]=branch
                for j in [*range(8,15),15,16,18]:
                    region=REG[j]
                    k=kernel[:,j]
                    weight=w*k*common
                    known=light*k[:,None]
                    common_light=known*common[:,None]
                    total=common_light.sum(axis=0)
                    assert (total>0).all()
                    fractions={}
                    for category,select in [('below35',c<35),('above69',c>69),('outside',(c<35)|(c>69)),('undefined',~np.isfinite(c))]:
                        fractions[category]=(common_light[select].sum(axis=0)/total).tolist()
                    branch[region]=dict(shielding_light_fraction=fractions,
                        excluded_share_of_individually_known_light=(known[~common].sum(axis=0)/known.sum(axis=0)).tolist(),
                        largest_draw_share=(common_light.max(axis=0)/total).tolist(),
                        effective_draws=(total**2/(common_light**2).sum(axis=0)).tolist())
                    lw=[logsum(x) for x in common_light.T]
                    ratio=difference(*lw)
                    ratio=(ratio[0]+3*np.log10(FREQ[1]/FREQ[0]),ratio[1])
                    q=dict(R=ratio,W13=lw[0],W18=lw[1])
                    if j==18:
                        el=[logsum(weight*x) for x in raw[:,3:7].T]
                        q['Ravail']=difference(difference(el[1],el[0]),difference(el[3],el[2]))
                        q['Rmol']=difference(*[logsum(weight*np.where(common,x,0.)) for x in state[:,b,4:6].T])
                        ref=next(r for r in profiles if (r['cohort'],r['region'],r['branch'])==(cohort,region,name))
                        for key,field in [('Ravail','log_R_availability'),('Rmol','log_R_molecular'),('R','log_R_W')]:
                            check(interval(q[key]),ref[field])
                    layers[name,j]=q
            def contrast(effect,j):
                spec=ctrl['definitions'][effect]
                a,b=[layers[spec[key],j] for key in ('numerator','denominator')]
                return {k:difference(a[k],b[k]) for k in a}
            for effect in ctrl['definitions']:
                values=contrast(effect,18)
                np.testing.assert_allclose(values['R'][0],values['W13'][0]-values['W18'][0],atol=1e-11)
                rows={r['domain']:r for r in ctrl['rows'] if (r['cohort'],r['effect'],r['region'])==(cohort,effect,'full_field')}
                check(interval(values['R']),rows['five_branch_common']['log_response'])
                out['domain_max_pp'][effect]=abs(rows['five_branch_common']['percent_response']-rows['pair_qualified']['percent_response'])
                out['responses'][effect]={k:interval(val,True) for k,val in values.items()}
            for effect in ['exchange_actual','exchange_uniform']:
                inner,outer=[contrast(effect,j)['R'] for j in (15,16)]
                out['outer_minus_inner_exchange'][effect]=dict(inner=interval(inner,True),outer=interval(outer,True),
                    difference_dex=interval(difference(outer,inner)))
            out['interaction_dex']=interval(difference(contrast('exchange_actual',18)['R'],contrast('exchange_uniform',18)['R']))
            if cohort=='outer':
                def fit(name,omit=None):
                    ids=np.array([j for j in range(8,15) if j!=omit])
                    # Intercept and slope fitted to log ratios of 1 kpc annuli.
                    weights=np.linalg.pinv(np.column_stack([np.ones(len(ids)),ids+.5]))[1]
                    vals,scores=zip(*(layers[name,j]['R'] for j in ids))
                    return weights@vals,weights@np.stack(scores)
                for row in slopes:
                    check(interval(fit(row['branch'])),row['outer_8_15_slope_dex_kpc'])
                delta=difference(fit(BR[4]),fit(BR[0]))
                out['uniform_off_minus_full_dex_per_kpc']=interval(delta)
                out['paired_slopes_dex_per_kpc']={}
                for effect,spec in ctrl['definitions'].items():
                    d=difference(fit(spec['numerator']),fit(spec['denominator']))
                    out['paired_slopes_dex_per_kpc'][effect]=interval(d)
                # The net slope shift must equal either path through the 2x2 controls.
                for first,second in [('exchange_actual','actual_minus_uniform_off'),
                                     ('actual_minus_uniform_on','exchange_uniform')]:
                    shifts=out['paired_slopes_dex_per_kpc']
                    np.testing.assert_allclose(delta[0],-shifts[first]['point']-shifts[second]['point'],atol=1e-11)
                out['omit_one_annulus_diagnostic']={REG[j]:{n:float(fit(n,j)[0]) for n in (BR[0],BR[4])} for j in range(8,15)}
    return answer

def disk(work,res):
    counts=np.array([r['original_pixels'] for r in read(res/'model/spatial_support_gate.json')['rows']])
    with h5py.File(work/'sigmaNT_fullparent_20261124/sample.h5') as f:
        g=f['global']
        w=g['nuclei'][:]/g['pi'][:]
        interval=estimate(g)
        ids=g['parent_row'][:]
    with np.load(work/'disk_only_benchmark_envfix_20261124/geometry.npz') as f:
        np.testing.assert_array_equal(ids,f['parent_rows'])
        k=f['kernel'][:,0,:]*counts
    with np.load(work/'sigmaNT_fullparent_20261124/population_sigma.npz') as f:
        v,ok=f['values'][:2048,1,0,7:9],f['qualified'][:2048,:,0].all(axis=1)
    with np.load(work/'derived_cache_population_20261120/population_diagnostic.npz') as f:
        ok &= f['audit_inclusion_mask'].reshape(4096,2,5)[:2048,0,0].astype(bool)
    assert ok.sum()==1875
    def ratio(kernel):
        parts=np.where(ok[:,None],v,0.)*(kernel*w)[:,None]
        return difference(*[logsum(col) for col in parts.T])
    outer,middle,inner=[ratio(x) for x in (k[:,4],k[:,2]-k[:,4],k[:,0]-k[:,2])]
    ref=read(res/'radial/annular_comparison.json')['model']['clump_sigma2']['contrast_4_6_minus_0p5_2']
    check_ref=interval(difference(outer,inner))
    np.testing.assert_allclose([check_ref['point'],check_ref['standard_error']],[ref['delta_log_R13_18'],ref['sampling_se']],atol=1e-10)
    obs={str(r['integrated_width_km_s']):r['outer_minus_middle'] for r in read(res/'radial/joint_noise.json')['rows'] if r['block_channels']==4}
    assert len(obs)==3
    return dict(annuli_kpc=[[2,4],[4,6]],model_n=1875,model_dex=interval(difference(outer,middle)),observed_dex_by_window=obs)

if __name__=='__main__':
    if os.uname().nodename.startswith('gadi-'):
        assert os.environ.get('PBS_JOBID')
    ap=argparse.ArgumentParser()
    for key in ('workflow','results','output'):
        ap.add_argument('--'+key,required=True,type=Path)
    args=ap.parse_args()
    data=dict(native=native(args.workflow,args.results),disk=disk(args.workflow,args.results),
        scope='Exploratory. Native log10 contrasts use sigma=2 five-state intersection, inverse probability and full stratified FPC. Light arrays [13CO,C18O]. Excluded fraction refers only to emission already known in each state. Disk observations use archived joint noise, block=4. No physical or multiplicity correction.')
    args.output.write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')
    print('Checked native slopes, line responses and matched disk contrast.')
