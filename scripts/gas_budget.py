"""Replay the primary 2–6 kpc mass and light budget, both helium conventions."""
import json,os,sys,argparse
from pathlib import Path
import numpy as np,h5py
from empire_check import spectrum,names

def calculate(root,empire):
    with h5py.File(root/'sigmaNT_fullparent_20261124/sample.h5') as f:
        g=f['global']
        row=g['parent_row'][:]
        mass=g['mass'][:]/g['pi'][:]
        nuclei=g['nuclei'][:]/g['pi'][:]
    with np.load(root/'sigmaNT_fullparent_20261124/population_sigma.npz') as f:
        ok=f['qualified'][:2048,:,0].all(1)
        clump=f['values'][:2048,:,0,:]
    with np.load(root/'derived_cache_population_20261120/population_diagnostic.npz') as f:
        ok &= f['audit_inclusion_mask'].reshape(4096,2,5)[:2048,0,0].astype(bool)
        un=f['audit_values'].reshape(4096,2,5,27)[:2048,0,0]
    assert int(ok.sum())==1875
    states=np.concatenate([clump,un[:,None,:]],axis=1)[ok]
    mol=mass[ok,None]*2*states[:,:,2]
    line=nuclei[ok,None]*states[:,:,6]*(2.99792458e10/115271201800.)**3/(8*np.pi*1.380649e-16*1.e5*3.0856775814913673e18**2)
    out={}
    with np.load(root/'disk_only_benchmark_envfix_20261124/geometry.npz') as f:
        np.testing.assert_array_equal(row,f['parent_rows'])
        m51=f['kernel'][:,0,2]
    with np.load(root/'observational_bridge_unitfix_20261125/aligned_spectra.npz') as f:
        t=f['b33_a2']
    with np.load(empire) as z:
        np.testing.assert_array_equal(row,z['parent_row'])
        for name in ['M51_33',*names]:
            k=m51 if name=='M51_33' else z[name+'_kernel'][:,0,2]
            obs=spectrum(t if name=='M51_33' else z[name+'_spectra'][2])[0]
            gas=mass@k
            h=k[ok]@mol
            w=k[ok]@line
            alpha=h/w
            out[name]=dict(W12_obs=obs,gas=gas,missing_fraction=mass[~ok]@k[~ok]/gas,
                  molecular_model_He=h.tolist(),W12_model=w.tolist(),alpha_model_He=alpha.tolist(),
                  alpha_136=float(alpha[1]*.76*1.36),required_if_active_molecular=float(.76*1.36*gas/obs),
                  observed_over_model=(obs/w).tolist())
    return out
def check(data,prior):
    for name,d in data.items():
        base=prior[name]['2-6']
        def equal(a,b):np.testing.assert_allclose(a,b,rtol=1.e-9,atol=1.e-12)
        equal(base['W_obs']['standard'],d['W12_obs'])
        row=base['0']
        equal(row['gas'],d['gas'])
        equal(row['not_common_fraction'],d['missing_fraction'])
        equal(row['alpha_needed_all_active_136'],d['required_if_active_molecular'])
        for i,key in enumerate(('clump_sigma1','clump_sigma2','clump_sigma4','no_clump_sigma2')):
            c=row['states'][key]
            equal(c['W'][0],d['W12_model'][i])
            equal(c['alpha_modelHe'],d['alpha_model_He'][i])
            equal(c['Sigma_mol_modelHe'],d['molecular_model_He'][i])
            equal(c['Wgap'],d['observed_over_model'][i])
        equal(row['states']['clump_sigma2']['alpha_136'],d['alpha_136'])
def write_tex(data,path):
    assert set(data)==set(names+['M51_33'])
    lines=[]
    for key,name,i in [('CommonAlpha','alpha_136',None),('RequiredAlpha','required_if_active_molecular',None),('BrightGap','observed_over_model',2)]:
        x=[d[name] if i is None else d[name][i] for d in data.values()]
        assert min(x)>0
        lines.append(r'\newcommand{\%s}{%.2f--%.2f}'%(key,min(x),max(x)))
    d=data['M51_33']
    for key,scale in [('ClumpMass','molecular_model_He'),('ClumpLight','W12_model')]:
        lines.append(r'\newcommand{\%s}{%.2f}'%(key,d[scale][1]/d[scale][3]))
    lines.append(r'\newcommand{\ClumpEmissivity}{%.2f}'%(d['alpha_model_He'][3]/d['alpha_model_He'][1]))
    path.write_text('\n'.join(lines)+'\n')
if __name__=='__main__':
    if os.uname().nodename.startswith('gadi-'):assert os.environ.get('PBS_JOBID')
    p=argparse.ArgumentParser()
    p.add_argument('result',type=Path)
    p.add_argument('--tex',type=Path)
    p.add_argument('--workflow',type=Path)
    p.add_argument('--empire',type=Path)
    p.add_argument('--prior',type=Path)
    args=p.parse_args()
    if args.workflow:
        data=calculate(args.workflow,args.empire)
        if args.prior:check(data,json.loads(args.prior.read_text()))
        args.result.write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')
    else:data=json.loads(args.result.read_text())
    if args.tex:write_tex(data,args.tex)
