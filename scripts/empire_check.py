"""Replay the eight EMPIRE comparisons from aligned stacks and per-draw kernels."""
import argparse,os,json
from pathlib import Path
import numpy as np
import h5py

names=['ngc0628','ngc2903','ngc3184','ngc3627','ngc4254','ngc4321','ngc5055','ngc6946']
rings=['2-4','4-6','2-6']
v=np.arange(-160,161,4)
def ratio(w):
    return float(w[1]/w[2]) if min(w[1:])>0 else None
def spectrum(x,width=100,order=1,lo=100):
    off=abs(v)>=lo
    use=abs(v)<=width/2
    if order>=0:
        a=np.vander(v/160.,order+1)
        x=x-a@np.linalg.lstsq(a[off],x[off],rcond=None)[0]
    return 4*x[use].sum(0)
def obs(y,setting):
    w=np.array([spectrum(t,*setting) for t in y])
    r=[ratio(t) for t in w]
    delta=float(np.log10(r[1]/r[0])) if all(r[:2]) else None
    return dict(W=w.tolist(),R=r,delta=delta)
def noise(y,seed,count):
    # All lines and, for the joint test, both rings share the channel indices.
    a=np.column_stack([np.ones(len(v)),v/160])
    off=abs(v)>=100
    res=y-a@np.linalg.lstsq(a[off],y[off],rcond=None)[0]
    starts=np.array([i for i in range(len(v)-3) if off[i:i+4].all()])
    steps=np.random.default_rng(seed).choice(starts,(count,21,1))
    t=res[(steps+np.arange(4)).reshape(count,-1)[:,:len(v)]]
    # Symmetry removes the odd term of a least-squares affine fit.
    return 4*t[:,abs(v)<=50].sum(1)-100*t[:,off].mean(1)
def interval(w,draws):
    a,b=w[1:]
    s,t,u=np.cov(draws[:,1:].T).flat[[0,1,3]]
    coef=[b*b-1.96**2*u,-2*(a*b-1.96**2*t),a*a-1.96**2*s]
    roots=np.roots(coef)
    return sorted(roots.tolist()) if coef[0]>0 and np.isrealobj(roots) and min(roots)>0 and min(a,b)>0 else None
def physical(root):
    d=root/'sigmaNT_fullparent_20261124'
    with h5py.File(d/'sample.h5') as f:
        g=f['global']
        row=g['parent_row'][:]
        st=g['stratum'][:].astype(int)
        counts=g['population'][:]
        wt=g['nuclei'][:]/g['pi'][:]
    with np.load(d/'population_sigma.npz') as f:
        good=f['qualified'][:2048,:,0].all(1)
        emit=f['values'][:2048,1,0,6:9]
    with np.load(root/'derived_cache_population_20261120/population_diagnostic.npz') as f:
        good &= f['audit_inclusion_mask'].reshape(4096,2,5)[:2048,0,0].astype(bool)
    assert good.sum()==1875
    nu=np.array([115271201800.,110201354300.,109782173400.])
    conv=(2.99792458e10/nu)**3/(8*np.pi*1.380649e-16*1.e5*3.0856775814913673e18**2)
    light=np.where(good[:,None],emit*conv*wt[:,None],0)
    def se(score):
        var=0.
        for h in np.unique(st):
            x=score[st==h]
            n=len(x)
            if n<counts[h]:
                assert n>1
                var+=n*(1-n/counts[h])*np.var(x,ddof=1)
        return float(np.sqrt(var))
    return row,light,se
def model(k,light,se):
    w=k.T@light
    x=k.T[:,:,None]*light[None,:,:]/w[:,None,:]
    a=(x[:,:,1]-x[:,:,2])/np.log(10.)
    ratio=w[:,1]/w[:,2]
    return dict(W=w.tolist(),R=ratio.tolist(),delta=float(np.log10(ratio[1]/ratio[0])),
                se=se(a[1]-a[0]),logR_se=se(a[2]),peak=x.max(1).tolist(),
                n_eff=(1/np.sum(x**2,axis=1)).tolist())
def run(workflow,archive):
    row,light,se=physical(workflow)
    data={}
    with np.load(archive,allow_pickle=False) as z:
        np.testing.assert_array_equal(z['parent_row'],row)
        np.testing.assert_array_equal(z['v'],v)
        for j,name in enumerate(names):
            y=z[name+'_spectra']
            out={}
            for key,setting in [('standard',(100,1)),('no_extra',(100,-1)),('short',(60,1)),('wide',(164,1)),
                                ('quadratic',(100,2)),('far',(100,1,120))]:
                out[key]=obs(y,setting)
            standard=out['standard']
            w=np.array(standard['W'])
            ci=[interval(w[i],noise(y[i],1505+i,2000)) for i in range(3)]
            # Separate fixed seeds, independent of target order and missing regions.
            errors=noise(np.column_stack([y[0,:,1:],y[1,:,1:]]),90200+j,4000)
            m=w[:2,1:].ravel()
            valid=bool(all(ci[:2]) and np.all(m>1.96*errors.std(0,ddof=1)))
            out.update(CI=ci,valid=valid,delta_se=float(np.std(errors@(np.array([-1,1,1,-1])/m/np.log(10)),ddof=1)) if valid else None)
            out['model']={str(angle):model(z[name+'_kernel'][:,i],light,se) for i,angle in enumerate((0,90))}
            n=z[name+'_counts']
            np.testing.assert_allclose(np.average(y[:2],weights=n[:2],axis=0),y[2],atol=2e-12)
            out.update(pixels=n.tolist(),geometry=json.loads(str(z[name+'_geom'])))
            data[name]=out
    return data
if __name__=='__main__':
    if os.uname().nodename.startswith('gadi-'):assert os.environ.get('PBS_JOBID')
    ap=argparse.ArgumentParser()
    ap.add_argument('workflow',type=Path)
    ap.add_argument('archive',type=Path)
    ap.add_argument('output',type=Path)
    p=ap.parse_args()
    p.output.write_text(json.dumps(run(p.workflow,p.archive),indent=1,allow_nan=False)+'\n')
