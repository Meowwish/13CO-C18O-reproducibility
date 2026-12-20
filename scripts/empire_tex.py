"""Format the EMPIRE appendix from the archived, unrounded diagnostics."""
import json,sys,os,math
from pathlib import Path
if os.uname().nodename.startswith('gadi-'):assert os.environ.get('PBS_JOBID')
data=json.loads(Path(sys.argv[1]).read_text())
assert len(data)==8
def f(x):return '---' if x is None else f'{x:.2f}'
def d(x,se=None):
    if x is None:return '---'
    return '$%+.3f%s$'%(x,'' if se is None else r'\pm%.3f'%se)
rows=[r'\begin{tabular}{@{}lrrrrrrrrrr@{}}',r'\hline',
      r'NGC & Beam & $f_{4-6}$ & $W_{12}^{\rm obs}$ & $W_{12}^{\rm mod}$ & $R^{\rm obs}$ & $R^{\rm mod}$ & $\Delta^{\rm obs}$ & $\Delta^{\rm no\,fit}$ & $\Delta^{\rm mod}$ & $\Delta^{90^\circ}$\\',
      r'\hline']
for name,row in sorted(data.items()):
    z=row['geometry']
    s=row['standard']
    m=row['model']['0']
    m90=row['model']['90']
    areas=z['area']
    ok=row['valid']
    assert ok==bool(row['delta_se'] is not None)
    r=s['R'][2] if row['CI'][2] is not None else None
    if r is not None:
        assert math.isclose(r,s['W'][2][1]/s['W'][2][2])
    assert m['W'][2][0]<s['W'][2][0]
    rows.append(' & '.join([str(int(name[3:])), f(z['parameters']['beam_kpc']),f(areas[1]),
             f(s['W'][2][0]),f(m['W'][2][0]),f(r),f(m['R'][2]),
             d(s['delta'],row['delta_se']) if ok else '---',
             d(row['no_extra']['delta']) if ok else '---',
             d(m['delta'],m['se']),d(m90['delta'])])+r'\\')
rows.extend([r'\hline',r'\end{tabular}'])
Path(sys.argv[2]).write_text('\n'.join(rows)+'\n')

# Numerical statements in Sections 6 and 8 refer to the reference extraction.
good=[x for x in data.values() if x['CI'][2] is not None]
assert len(good)==7 and all(x['standard']['R'][2]<x['model']['0']['R'][2] for x in good)
assert sum(7.99<=x['standard']['R'][2]<=8.60 for x in good)==5
assert data['ngc3184']['standard']['W'][2][2]<0 and data['ngc2903']['no_extra']['W'][1][2]<0
assert data['ngc0628']['standard']['delta']<0<data['ngc0628']['quadratic']['delta']
for key,ref in [('ngc5055',(.050,.041,.193)),('ngc4254',(.046,.034,.039)),('ngc4321',(.227,.044,.215))]:
    x=data[key]
    assert tuple(round(t,3) for t in (x['standard']['delta'],x['model']['0']['delta'],x['no_extra']['delta']))==ref
