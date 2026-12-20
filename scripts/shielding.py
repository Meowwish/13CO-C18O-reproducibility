"""Replay paired outer slopes with matrix weights for the original stratified design.
Use the two data bundles. No thermal or chemical evolution is performed here.
"""
import json,sys,os
from pathlib import Path
import numpy as np
import h5py
if os.uname().nodename.startswith('gadi-'):
    assert os.environ.get('PBS_JOBID')
def compute(wf,matched):
    d=wf/'sigmaNT_fullparent_20261124'
    with h5py.File(d/'sample.h5') as h:
        g=h['outer']
        st,N=g['stratum'][:],g['population'][:]
        pi=g['pi'][:]
        weights=g['kernel'][:,1,8:15].T*(g['nuclei'][:]/pi)
    with np.load(matched) as f:
        ok=f['valid'][:,2048:]
        data=f['lv'][:,2048:,0]
        thin=f['thin'][:,2048:,0,1:]
        phys=f['physical'][0,2048:,0]
        ion=f['ion'][0,2048:,0]
    with np.load(d/'population_sigma.npz') as f:
        np.testing.assert_array_equal(ok[0],f['qualified'][2048:,1])
        gas=f['raw'][2048:,0]
        original=f['values'][2048:,1,0,7:9]
    native=ok[0].all(axis=1)
    common=ok.all(axis=(0,2))
    full=ok[:,:,0].all(axis=0)
    assert [native.sum(),common.sum(),full.sum()]==[1911,1831,1988]
    # Grouped covariance of totals. All 2048 draws remain in the stratum sizes.
    groups=[]
    for k in np.unique(st):
        rows=np.flatnonzero(st==k)
        n=len(rows)
        np.testing.assert_allclose(pi[rows],n/N[k],rtol=1e-12)
        if n<N[k]:
            assert n>1
            groups.append((rows,n*(1-n/N[k])))
    def estimate(point,score):
        v=sum(a*np.var(score[ix],ddof=1) for ix,a in groups)
        e=np.sqrt(v)
        return dict(point=float(point),standard_error=float(e),interval_95=[float(point-1.96*e),float(point+1.96*e)])
    def run(mask,omit=None):
        rings=np.array([r for r in range(7) if r!=omit])
        if omit is not None:
            assert len(rings)==6 and omit not in rings
        radii=8.5+rings
        fit=np.linalg.pinv(np.column_stack([np.ones(len(rings)),radii]))[1]
        def line(x):
            y=weights[rings]*np.where(mask,x,0.)
            totals=y.sum(axis=1)
            assert (totals>0).all()
            return np.r_[fit@np.log10(totals),fit@(y/totals[:,None])/np.log(10.)]
        results={}; lines={}
        for j,key in enumerate(['selective','equal']):
            free=np.divide(data[j,:,7:9],data[j,:,19:21],out=np.zeros_like(data[j,:,7:9]),where=mask[:,None])
            for label,arr in [('LVG',data[j,:,7:9]),('unit_escape',free),
                              ('thin_SE',thin[j]),('mol',data[j,:,4:6])]:
                a,b=map(line,arr.T)
                results[key+'_'+label]=a-b
                if j==0:
                    lines[label]=(a,b)
                else:
                    results['equal_minus_selective_'+label]=a-b-results['selective_'+label]
                    results['change_'+label+'_13']=a-lines[label][0]
                    results['change_'+label+'_18']=b-lines[label][1]
            results[key+'_net_transfer']=results[key+'_LVG']-results[key+'_thin_SE']
            results[key+'_direct_escape']=results[key+'_LVG']-results[key+'_unit_escape']
            results[key+'_population_feedback']=results[key+'_unit_escape']-results[key+'_thin_SE']
        results['shielding_by_transfer']=results['equal_net_transfer']-results['selective_net_transfer']
        return {k:estimate(t[0],t[1:]) for k,t in results.items()}
    out={'counts':[int(x.sum()) for x in [native,common,full]],'common':run(common),'full_only':run(full),
         'omit':{str(j+8):run(common,omit=j)['equal_minus_selective_LVG'] for j in range(7)},
         'native_plus_equal_full':run(native&full),'native_plus_equal_full_count':int((native&full).sum())}
    def flux(mask):
        return weights@np.where(mask[:,None],original,0.)
    out['lost_by_ring_13_18']=(1.-flux(common)/flux(native)).tolist()
    out['lost_outer_13_18']=(1.-flux(common).sum(axis=0)/flux(native).sum(axis=0)).tolist()
    # Independent diagnostics of leverage and emitting conditions.
    out['conditions']={}
    for l in [0,1]:
        y=weights*np.where(common,data[0,:,7+l],0.)
        y/=y.sum(axis=1)[:,None]
        def med(v):
            order=np.argsort(v)
            return [float(v[order[np.searchsorted(np.cumsum(row[order]),.5)]]) for row in y]
        fields=dict(nH=gas[:,0],NH=gas[:,1],Tg=data[0,:,0],AV=phys[:,0],tau=data[0,:,10+l],
                    Cplus=ion.sum(axis=1),Tex=data[0,:,13+l])
        out['conditions'][('13CO','C18O')[l]]=dict(medians={k:med(v) for k,v in fields.items()},
            top_share=y.max(axis=1).tolist(),effective_draws=(1./np.sum(y*y,axis=1)).tolist())
    return out
if __name__=='__main__':
    result=compute(Path(sys.argv[1]),Path(sys.argv[2]))
    Path(sys.argv[3]).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
