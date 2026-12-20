"""Recalculate the M51 annular comparison and write its TeX macros."""
import argparse, json, os
from pathlib import Path
from math import log10, isclose

RINGS=('0.5-2','2-4','4-6')
def verify_maps(directory, support, regions):
    import numpy as np
    from astropy.io import fits
    from astropy.wcs import WCS
    from scipy.ndimage import map_coordinates
    header=fits.getheader(directory/'ngc5194_c18o10.fits')
    assert header['CUNIT3'].strip() in ('M/S','m/s')
    header['CUNIT3']='m/s'
    ra,dec=WCS(header).celestial.pixel_to_world_values(*np.indices(support.shape)[::-1])
    a,d=np.deg2rad(ra),np.deg2rad(dec)
    a0,d0,phi,inc=np.deg2rad([202.46958333333333,47.19527777777778,173,22])
    scale=8580/(np.sin(d0)*np.sin(d)+np.cos(d0)*np.cos(d)*np.cos(a-a0))
    e=np.cos(d)*np.sin(a-a0)*scale
    n=(np.cos(d0)*np.sin(d)-np.sin(d0)*np.cos(d)*np.cos(a-a0))*scale
    r=np.hypot(e*np.sin(phi)+n*np.cos(phi),(-e*np.cos(phi)+n*np.sin(phi))/np.cos(inc))
    images=[]
    for key in ('tco10','c18o10'):
        image,h=fits.getdata(directory/f'ngc5194_{key}_mom0_33as.fits',header=True)
        assert h['BUNIT'].strip()=='K km s-1' and h['LINE'].strip().lower()==key
        assert all(abs(h[b]*3600-33)<1.e-6 for b in ['BMAJ','BMIN'])
        if h.get('CUNIT3')=='M/S':
            h['CUNIT3']='m/s'
        x,y=WCS(h).celestial.world_to_pixel_values(ra,dec)
        images.append(map_coordinates(image.squeeze().astype(float),[y,x],order=1,cval=np.nan))
    for k,row in regions.items():
        lo,hi=map(float,k.split('-'))
        take=support & (r>=lo) & (r<hi)
        assert int(take.sum())==row['pixels']
        w=np.asarray(images)[:,take]
        assert np.isfinite(w).all()
        np.testing.assert_allclose(w.mean(axis=1),row['W_maps'],rtol=1e-9,atol=1e-10)

def verify_spectra(path,maps,data):
    import numpy as np
    with np.load(path) as z:
        v=z['relative_velocity']
        np.testing.assert_array_equal(v,np.arange(-160,161,4))
        use=abs(v)<=50
        off=abs(v)>=100
        assert use.sum()==25 and v[use].sum()==v[off].sum()==0
        for k,j in zip((*RINGS,'2-6'),(5,6,4,2)):
            t=z[f'b33_a{j}'][:,1:]
            # Symmetry cancels the odd part of the fitted affine baseline.
            raw=4*t[use].sum(axis=0)
            ref=raw-100*t[off].mean(axis=0)
            np.testing.assert_allclose(ref,data['regions'][k]['W_stack'],atol=3e-7,rtol=0)
            if k in RINGS:
                np.testing.assert_allclose(raw,data['no_additional_baseline'][k]['W'],atol=3e-7,rtol=0)
        if maps:
            verify_maps(maps,z['b33_support'],data['regions'])

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('radial',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--spectra',type=Path)
    ap.add_argument('--maps',type=Path)
    args=ap.parse_args()
    if os.uname().nodename.startswith('gadi-'):
        assert os.environ.get('PBS_JOBID')
    if args.maps and not args.spectra:
        ap.error('--maps requires --spectra')
    data=json.loads((args.radial/'extraction.json').read_text())
    old=json.loads((args.radial/'annular_comparison.json').read_text())
    if args.spectra:
        verify_spectra(args.spectra,args.maps,data)
    r=data['regions']
    raw=data['no_additional_baseline']
    assert [r[k]['pixels'] for k in (*RINGS,'2-6')]==[395,1261,2096,3357]
    for k in RINGS:
        assert raw[k]['n']==r[k]['pixels']
        assert isclose(r[k]['stack_R'],old['observed'][k]['100']['R13_18']['point'],abs_tol=1e-6)
        assert isclose(raw[k]['ratio'],raw[k]['W'][0]/raw[k]['W'][1])
    for key,ratio in [('W_stack','stack_R'),('W_maps','moments_R')]:
        for row in r.values():
            assert isclose(row[ratio],row[key][0]/row[key][1])
        for i in range(2):
            combined=sum(r[k][key][i]*r[k]['pixels'] for k in RINGS[1:])/3357
            assert isclose(combined,r['2-6'][key][i],abs_tol=1e-7)
    def change(f,start='2-4'):
        return log10(f('4-6')/f(start))
    stack=change(lambda k:r[k]['stack_R'])
    maps=change(lambda k:r[k]['moments_R'])
    model=change(lambda k:old['model']['clump_sigma2'][k]['R13_18'])
    weak=change(lambda k:r[k]['W_maps'][1]/r[k]['W_stack'][1])
    strong=change(lambda k:r[k]['W_stack'][0]/r[k]['W_maps'][0])
    assert isclose(stack-maps,weak+strong)
    assert 0<maps<model<stack
    assert all(old['model']['clump_sigma2'][k]['R13_18']>max(r[k]['stack_R'],r[k]['moments_R']) for k in RINGS)
    c=data['checks']
    assert c['common']['n']==1831
    lo,hi=c['common']['shift']['single_draw_removal_range']
    a,b=c['negative_tau']['change_source_exchange_slope_shield'][-2:]
    assert abs(a)<0.0003 and abs(b)<0.00004
    lines=[]
    def macro(name,value):
        lines.append(r'\newcommand{\%s}{%s}'%(name,value))
    macro('MomentRings',', '.join(f"{r[k]['moments_R']:.2f}" for k in RINGS))
    macro('MomentDisk',f"{r['2-6']['moments_R']:.2f}")
    macro('LeverageRange','$%.4f$ to $%.4f$'%(lo,hi))
    macro('PeakOuter',f"{100*c['light_14_15']:.1f}")
    macro('OuterClip',' and '.join(f"{100*c['clip_8_15'][k]:.1f}" for k in ('13CO','C18O')))
    for key,value in [('StackOnly',stack),('MomentOnly',maps),('DiscOnly',model),
                      ('NoExtra',change(lambda k:raw[k]['ratio'])),('MethodGap',stack-maps),
                      ('WeakGap',weak),('MomentTotal',change(lambda k:r[k]['moments_R'],'0.5-2'))]:
        macro(key,f'{value:.3f}')
    args.output.write_text('\n'.join(lines)+'\n')
    print('Extraction verified. Spectra',bool(args.spectra),'FITS',bool(args.maps))
if __name__=='__main__':
    main()
