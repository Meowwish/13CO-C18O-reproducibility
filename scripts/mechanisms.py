"""Paired survey contrasts. Run with matched.npz and the existing Gadi bundle."""
import argparse,json,os
from pathlib import Path
import h5py
import numpy as np
from paired_science import estimate,logsum,difference as sub,BR,REG,FREQ,read,check
if os.uname().nodename.startswith('gadi-'):
    assert os.environ.get('PBS_JOBID')
FACTOR=3*np.log10(FREQ[1]/FREQ[0])
TRANS=('LVG','unit_escape','thin_SE')
def combine(p,coeff):
    return np.asarray(coeff)@np.array([x[0] for x in p]),np.asarray(coeff)@np.stack([x[1] for x in p])

def survey_checks(pair,iv,g):
    # Independent stratum loop, preserving the zero contributions from excluded draws.
    h,N=g['stratum'][:],g['population'][:]
    x=pair[1]
    var=0.
    for j in np.unique(h):
        y=x[h==j]
        if len(y)<N[j]:
            var+=len(y)*(1.-len(y)/N[j])*np.var(y,ddof=1)
    np.testing.assert_allclose(np.sqrt(var),iv['standard_error'],atol=1e-11,rtol=1e-8)

def physical(z,w,m,sl,b,j):
    use=w>0
    v=z['lv'][m,sl,b][use]
    p=z['physical'][m,sl,b][use]
    a=z['raw'][sl,b][use]
    ion=z['ion'][m,sl,b][use]
    y=w[use]*v[:,6+j]
    assert y.sum()>0 and np.all(y>0)
    negative=w<0
    neg_light=float(-(w[negative]@z['lv'][m,sl,b,6+j][negative])/y.sum())
    assert neg_light<1.e-9,('signed kernel light fraction',neg_light)
    y/=y.sum()
    def quantile(x):
        order=np.argsort(x)
        assert np.isfinite(x).all()
        return x[order][np.searchsorted(np.cumsum(y[order]),[.16,.50,.84])].tolist()
    fields=dict(nH_cm3=a[:,0],NH_cm2=a[:,1],dVdr_kms_pc=a[:,2],AV_mag=p[:,0],Cn=p[:,1],effective_nH_cm3=p[:,2],
        Tg_K=v[:,0],Tex_K=v[:,12+j],tau=v[:,9+j],beta=v[:,18+j],x12Cplus=ion[:,0],x13Cplus=ion[:,1],
        fraction_C_in_ions=(ion[:,0]+ion[:,1])/(a[:,3]+a[:,4]))
    return dict(quantiles={k:quantile(x) for k,x in fields.items()},
        cold_fraction=float(y[v[:,0]<34.8].sum()),opaque_fraction=float(y[v[:,9+j]>=1].sum()),
        largest_draw=float(y.max()),concentration=float(1/(y@y)),negative_light_abs_fraction=neg_light)

def one(z,g,sl,domain,mask,ops,coeff,include,props=False):
    inv=g['nuclei'][:]/g['pi'][:]
    interval=estimate(g)
    entries={}
    for b in include:
        raw=z['raw'][sl,b]
        reg={}; distribution={}; totals={}
        for key,k in ops.items():
            w=k[mask]*inv[mask]
            assert w.sum()>0
            def score(x):
                point,s=logsum(w*x)
                full=np.zeros(len(mask));full[mask]=s
                return point,full
            el=[score(x) for x in raw[mask,3:7].T]
            current={'avail':sub(sub(el[1],el[0]),sub(el[3],el[2]))}
            for m,prefix in enumerate(('selective','equal')):
                v=z['lv'][m,sl,b][mask]
                th=z['thin'][m,sl,b][mask]
                current[prefix+'_mol']=sub(score(v[:,4]),score(v[:,5]))
                for t,x in zip(TRANS,(v[:,7:9],v[:,7:9]/v[:,19:21],th[:,1:3])):
                    assert np.isfinite(x).all() and (x>0).all()
                    r=sub(score(x[:,0]),score(x[:,1]))
                    current[prefix+'_'+t]=(r[0]+FACTOR,r[1])
            totals[key]=current
            reg[key]={k:interval(pair) for k,pair in current.items()}
            if props and b in (0,2,4):
                distribution[key]={}
                for m,model in enumerate(('selective','equal')):
                    distribution[key][model]={species:physical(z,k*inv*mask,m,sl,b,j) for j,species in enumerate(('CO','13CO','C18O'))}
        stats={}
        for name,terms in coeff.items():
            q={k:combine([totals[j][k] for j in terms],list(terms.values())) for k in current}
            for mode in ('selective','equal'):
                L,F,T,M=[q[mode+'_'+t] for t in (*TRANS,'mol')]
                # log LVG = log avail + (mol-avail) + (T-mol) + (F-T) + (L-F).
                q[mode+'_mol_over_avail']=sub(M,q['avail'])
                q[mode+'_thin_over_mol']=sub(T,M)
                q[mode+'_population_feedback']=sub(F,T)
                q[mode+'_direct_escape']=sub(L,F)
                q[mode+'_net_transfer']=sub(L,T)
                parts=[q['avail'],sub(M,q['avail']),sub(T,M),sub(F,T),sub(L,F)]
                total=combine(parts,[1]*5)
                for x,y in zip(total,L):
                    np.testing.assert_allclose(x,y,atol=2e-12)
            for t in (*TRANS,'mol'):
                q['equal_minus_selective_'+t]=sub(q['equal_'+t],q['selective_'+t])
            q['shielding_by_transfer']=sub(q['equal_net_transfer'],q['selective_net_transfer'])
            q['joint_change']=sub(q['equal_thin_SE'],q['selective_LVG'])
            stats[name]=q
            if b in (0,4):
                for field in ('selective_LVG','equal_minus_selective_LVG','selective_direct_escape','selective_net_transfer'):
                    survey_checks(q[field],interval(q[field]),g)
            # A second point calculation on integrated sums, not the linearised variables.
            for m,mode in enumerate(('selective','equal')):
                v=z['lv'][m,sl,b][mask]
                for t,x in zip(TRANS,(v[:,7:9],v[:,7:9]/v[:,19:21],z['thin'][m,sl,b][mask,1:3])):
                    sums=np.array([ops[region][mask] for region in terms])@(inv[mask,None]*x)
                    lr=np.log10(sums[:,0]/sums[:,1])+FACTOR
                    point=(np.polyfit([REG.index(t)+.5 for t in terms],lr,1)[0] if name.startswith('slope') else lr[-1]-lr[0])
                    np.testing.assert_allclose(q[mode+'_'+t][0],point,atol=1e-10)
        entries[b]=(reg,distribution,stats)
    out=dict(domain=domain,draws=int(mask.sum()),states={},paired={})
    for b,(reg,distribution,stats) in entries.items():
        out['states'][BR[b]]=dict(profiles=reg,statistics={name:{k:interval(v) for k,v in t.items()} for name,t in stats.items()})
        if distribution: out['states'][BR[b]]['light_weighted']=distribution
    for label,a,b in [('exchange_actual',0,2),('exchange_uniform',3,4),('remove_old',1,0),
                      ('actual_minus_uniform_on',0,3),('actual_minus_uniform_off',2,4),('uniform_off_minus_full',4,0)]:
        if a not in entries or b not in entries: continue
        out['paired'][label]={}
        for statistic in coeff:
            left,right=[entries[i][2][statistic] for i in (a,b)]
            out['paired'][label][statistic]={k:interval(sub(left[k],right[k])) for k in left}
    return out

def run(args):
    assert read(args.control)['passed']
    wf=args.workflow; res=args.results
    with np.load(args.matched) as f:
        z={k:f[k] for k in f.files}
    with np.load(wf/'sigmaNT_fullparent_20261124/population_sigma.npz') as f:
        z['raw']=f['raw']; base=f['values'][:,1]; good=f['qualified'][:,1].astype(bool)
    np.testing.assert_array_equal(good,z['valid'][0])
    with np.load(wf/'disk_only_benchmark_envfix_20261124/geometry.npz') as f:
        sky=f['kernel'][:,0,:]; parents=f['parent_rows']
    counts=np.array([r['original_pixels'] for r in read(res/'model/spatial_support_gate.json')['rows']])
    k=sky*counts
    profiles=read(res/'native/profiles.json')['rows']
    orig=read(res/'native/radial_covariance_and_shapes.json')['outer_slopes']
    refdisk=read(res/'radial/annular_comparison.json')['model']['clump_sigma2']
    answer=dict(method='log10 brightness ratios from regional sums. Intervals nominal stratified FPC. Slopes in dex/kpc, other contrasts in dex. Light quantiles [16,50,84] per cent. Unit escape keeps LVG populations. thin_SE re-solves excitation. Equal shielding uses coupled thermal chemistry. No unqualified imputation.',frames={})
    for cohort,start in [('global',0),('outer',2048),('M51',0)]:
        sl=slice(start,start+2048)
        with h5py.File(wf/'sigmaNT_fullparent_20261124/sample.h5') as f:
            g=f['outer' if cohort=='outer' else 'global']
            native=good[sl].all(axis=1)
            joint=z['valid'][:,sl].all(axis=(0,2))
            pair=z['valid'][:,sl,0].all(axis=0)
            interval=estimate(g)
            inv=g['nuclei'][:]/g['pi'][:]
            if cohort=='M51':
                np.testing.assert_array_equal(g['parent_row'][:],parents)
                native=z['disk'].copy()
                joint &= native
                pair &= native
                ops={'0.5-2':(k[:,0]-k[:,2])/(counts[0]-counts[2]),'2-4':(k[:,2]-k[:,4])/(counts[2]-counts[4]),'4-6':sky[:,4],'2-6':sky[:,2]}
                coeff={'centre_to_disc':{'0.5-2':-1,'4-6':1},'disc_only':{'2-4':-1,'4-6':1}}
            else:
                ops={REG[j]:g['kernel'][:,1,j] for j in [*range(1,17),18]}
                coeff={'outer_minus_inner':{'inner_1_8':-1,'outer_8_15':1}}
                if cohort=='outer':
                    coeff['slope']={REG[j]:(j-11)/28 for j in range(8,15)}
                    for omit in range(8,15):
                        x=np.array([j for j in range(8,15) if j!=omit])
                        u=x-x.mean()
                        coeff['slope_without_'+REG[omit]]={REG[j]:c for j,c in zip(x,u/(u@u))}
            assert (native|~joint).all() and (pair|~joint).all()
            frame=dict(native_count=int(native.sum()),native={},excluded_native_light={})
            # Exact replay of manuscript native results using original labels, before restricting the domain.
            for b in (range(1) if cohort=='M51' else range(5)):
                lr={};lost={}
                for region,op in ops.items():
                    v=np.where(native[:,None],base[sl,b,7:9],0.)*(op*inv)[:,None]
                    r=sub(logsum(v[:,0]),logsum(v[:,1]))
                    lr[region]=(r[0]+FACTOR,r[1])
                    lost[region]=(v[~joint].sum(axis=0)/v.sum(axis=0)).tolist()
                    if cohort!='M51':
                        ref=next(r for r in profiles if (r['branch'],r['cohort'],r['region'])==(BR[b],cohort,region))
                        check(interval(lr[region]),ref['log_R_W'])
                stat={key:interval(combine([lr[j] for j in c],list(c.values()))) for key,c in coeff.items()}
                if cohort=='outer':
                    check(stat['slope'],next(r for r in orig if r['branch']==BR[b])['outer_8_15_slope_dex_kpc'])
                if cohort=='M51':
                    for j in ('0.5-2','2-4','4-6'):
                        np.testing.assert_allclose(lr[j][0],refdisk[j]['log_R13_18'],atol=1e-10)
                        np.testing.assert_allclose(interval(lr[j])['standard_error'],refdisk[j]['log_R13_18_sampling_se'],atol=1e-10)
                frame['native'][BR[b]]=stat
                frame['excluded_native_light'][BR[b]]=lost
            frame['common']=one(z,g,sl,'ten_states_both_transfers',joint,ops,coeff,range(5),True)
            frame['full_only']=one(z,g,sl,'Full_pair_both_transfers',pair,ops,coeff,[0])
            answer['frames'][cohort]=frame
            print(cohort,'native / joint / Full-only',native.sum(),joint.sum(),pair.sum(),flush=True)
    args.output.write_text(json.dumps(answer,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ('matched','control','workflow','results','output'):
        ap.add_argument('--'+k,required=True,type=Path)
    run(ap.parse_args())
