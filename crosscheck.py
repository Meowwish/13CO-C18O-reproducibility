"""Compare to the original matched calculation before assembling the manuscript."""
import json,os,sys
from pathlib import Path
import numpy as np
if os.uname().nodename.startswith('gadi-'): assert os.environ.get('PBS_JOBID')
a=json.loads(Path(sys.argv[1]).read_text())
b=json.loads(Path(sys.argv[2]).read_text())['frames']['outer']
assert a['counts']==[b['native_count'],b['common']['draws'],b['full_only']['draws']]
checks=[]
def check(x,y):
    for k in ['point','standard_error','interval_95']:
        np.testing.assert_allclose(x[k],y[k],atol=1e-11,rtol=1e-9)
    checks.append(1)
for domain in ('common','full_only'):
    s=b[domain]['states']['Full']['statistics']
    for k,r in a[domain].items():
        if not k.startswith('change_'):
            check(r,s['slope'][k])
    if domain=='common':
        for j,r in a['omit'].items():
            check(r,s[f'slope_without_annulus_{j}_{int(j)+1}']['equal_minus_selective_LVG'])
lost=b['excluded_native_light']['Full']
np.testing.assert_allclose(a['lost_by_ring_13_18'],[lost[f'annulus_{j}_{j+1}'] for j in range(8,15)],atol=1.e-10)
np.testing.assert_allclose(a['lost_outer_13_18'],lost['outer_8_15'],atol=1.e-10)
for j in range(8,15):
    for sp in ('13CO','C18O'):
        p=b['common']['states']['Full']['light_weighted'][f'annulus_{j}_{j+1}']['selective'][sp]
        q=a['conditions'][sp]
        np.testing.assert_allclose(p['largest_draw'],q['top_share'][j-8],atol=1e-10)
        for key,label in [('nH','nH_cm3'),('NH','NH_cm2'),('tau','tau'),('AV','AV_mag'),('Tg','Tg_K'),('Tex','Tex_K')]:
            np.testing.assert_allclose(p['quantiles'][label][1],q['medians'][key][j-8],rtol=1e-9)
record=dict(paired_and_single_slope_checks=len(checks),matched_counts=a['counts'],known_light_check=True,
            median_checks=84,independent_chemistry=False,passed=True)
print(record)
Path(sys.argv[3]).write_text(json.dumps(record,indent=2)+'\n')
