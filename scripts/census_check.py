"""Use all-particle mass records to stress-test the 2-6 kpc CO budget."""
import argparse,json,os
from pathlib import Path
import numpy as np
import h5py
from empire_check import names,spectrum

def read(p):
    return json.loads(p.read_text())

def recalc(root,empire):
    with h5py.File(root/'sigmaNT_fullparent_20261124/sample.h5') as f:
        g=f['global']
        row,h,N,pi,mass,nuc=[g[key][:] for key in ('parent_row','stratum','population','pi','mass','nuclei')]
    h=h.astype(int)
    n=np.bincount(h)[h]
    np.testing.assert_allclose(pi,n/N[h],rtol=1e-7)
    def se(x):
        means=np.bincount(h,weights=x)[h]/n
        return float(np.sqrt(np.sum((x-means)**2*n*(1-n/N[h])/np.maximum(n-1,1))))
    with np.load(root/'sigmaNT_fullparent_20261124/population_sigma.npz') as f:
        ok=f['qualified'][:2048,:,0].all(axis=1)
        states=f['values'][:2048,:,0]
    with np.load(root/'derived_cache_population_20261120/population_diagnostic.npz') as f:
        ok &= f['audit_inclusion_mask'].reshape(4096,2,5)[:2048,0,0].astype(bool)
        noc=f['audit_values'].reshape(4096,2,5,27)[:2048,0,0]
    states=np.concatenate([states,noc[:,None,:]],axis=1)
    assert ok.sum()==1875
    conv=(2.99792458e10/115271201800.)**3/(8*np.pi*1.380649e-16*1.e5*3.0856775814913673e18**2)
    with np.load(root/'disk_only_benchmark_envfix_20261124/geometry.npz') as f:
        np.testing.assert_array_equal(f['parent_rows'],row)
        k0=f['kernel'][:,0,2]
    with np.load(root/'observational_bridge_unitfix_20261125/aligned_spectra.npz') as f:
        m51=f['b33_a2']
    answer={}
    with np.load(empire) as e:
        np.testing.assert_array_equal(e['parent_row'],row)
        for g in ['M51_33',*names]:
            k=k0 if g=='M51_33' else e[g+'_kernel'][:,0,2]
            spec=m51 if g=='M51_33' else e[g+'_spectra'][2]
            observed={label:float(spectrum(spec,*args)[0]) for label,args in
               [('standard',(100,1)),('short',(60,1)),('wide',(164,1)),('no_extra',(100,-1))]}
            assert min(observed.values())>0
            gas=k*mass/pi
            sigma=2*gas[:,None]*np.where(ok[:,None],states[:,:,2],0.)
            light=(k*nuc/pi*conv)[:,None]*np.where(ok[:,None],states[:,:,6],0.)
            eta=sigma.sum(0)/light.sum(0)
            scores=(sigma/sigma.sum(0)-light/light.sum(0))/np.log(10)
            answer[g]=dict(sample=float(gas.sum()),sample_se=se(gas),
                alpha_model_He=eta.tolist(),log_alpha_se=[se(s) for s in scores.T],observed=observed)
    return answer

def summarize(radial,raw):
    total=read(radial/'census_totals.json')
    gas=read(radial/'gas_budget.json')
    census=read(radial/'census.json')
    assert sum(total['counts'])==126192499 and total['counts'][0]==43133718
    assert len(census)==9 and set(raw)==set(gas)=={d['name'] for d in census}
    out={}
    for d in census:
        name=d['name']
        g=gas[name];r=raw[name]
        assert d['regions'][-1]=='2-6' and d['selection_order']==total['groups']
        np.testing.assert_allclose(np.sum(list(d['census'].values()),axis=0),d['all_gas'],rtol=1e-10)
        np.testing.assert_allclose(r['alpha_model_He'],g['alpha_model_He'],rtol=1e-10)
        np.testing.assert_allclose([g['gas'],r['sample'],d['observed_W12'][-1],r['observed']['standard']],
            [d['sample'][-1],d['sample'][-1],g['W12_obs'],g['W12_obs']],rtol=1e-10)
        active=d['census']['active'][-1]
        allgas=d['all_gas'][-1]
        assert 0<active<=allgas
        alpha=np.array(r['alpha_model_He'])
        # Both masses and alpha use 1/X_H. The factors therefore cancel.
        tests={key:(val*alpha/allgas).tolist() for key,val in r['observed'].items()}
        w=g['W12_obs']
        z=(active-r['sample'])/r['sample_se']
        lim=tests['standard'][1]
        out[name]=dict(active=active,all_gas=allgas,active_share=active/allgas,
             diff_in_SE=z,alpha_req_active=1.36*.76*active/w,alpha_req_total=1.36*.76*allgas/w,
             gap_active=w*alpha[1]/active,gap_total=lim,all_gas_by_extraction=tests,
             nominal_sampling_lower=lim*10**(-1.96*r['log_alpha_se'][1]),
             min_extraction_fiducial=min(t[1] for t in tests.values()),
             min_extraction_all_states=min(min(t) for t in tests.values()))
        np.testing.assert_allclose([d['alpha_needed_all_gas_136'][-1],d['alpha_needed_all_active_136'][-1]],
                                   [out[name]['alpha_req_total'],out[name]['alpha_req_active']])
    return out

def macros(out,path):
    assert all(r['gap_total']>1 and abs(r['diff_in_SE'])<1 for r in out.values())
    s=[]
    for key,attr,fac,digits in [('InventoryShare','active_share',100,1),('InventoryAlpha','alpha_req_active',1,2),
                          ('AllGasGap','gap_total',1,2),('TotalAlpha','alpha_req_total',1,2)]:
        x=[row[attr]*fac for row in out.values()]
        s.append(r'\newcommand{\%s}{%.*f--%.*f}'%(key,digits,min(x),digits,max(x)))
    s.append(r'\newcommand{\MgasGap}{%.2f}'%out['M51_33']['gap_total'])
    path.write_text('\n'.join(s)+'\n')
if __name__=='__main__':
    if os.uname().nodename.startswith('gadi-'):assert os.environ.get('PBS_JOBID')
    p=argparse.ArgumentParser()
    p.add_argument('radial',type=Path)
    p.add_argument('result',type=Path)
    p.add_argument('--workflow',type=Path)
    p.add_argument('--empire',type=Path)
    p.add_argument('--tex',type=Path)
    p.add_argument('--compare',type=Path)
    a=p.parse_args()
    if a.workflow:
        raw=recalc(a.workflow,a.empire)
    else:
        raw=read(a.radial/'inventory.json')['inputs']
    out=summarize(a.radial,raw)
    if a.compare:
        for r in read(a.compare):
            d=out[r['target']]
            for key,other in [('gap_total','if_all_molecular_same_emissivity_gap'),
                ('gap_active','if_all_active_molecular_same_emissivity_gap'),('active_share','active_share'),
                ('min_extraction_fiducial','if_all_molecular_same_emissivity_gap_min'),('diff_in_SE','census_minus_sample_in_SE')]:
                np.testing.assert_allclose(d[key],r[other],rtol=1e-8,atol=1e-10)
    a.result.write_text(json.dumps(dict(inputs=raw,rows=out),indent=1,allow_nan=False)+'\n')
    if a.tex:macros(out,a.tex)
