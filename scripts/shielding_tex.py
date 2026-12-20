"""Produce the numerical text from the replayed effects and confidence intervals."""
import json,sys
from pathlib import Path
d=json.loads(Path(sys.argv[1]).read_text())
c=d['common']
def interval(x):
    lo,hi=x['interval_95']
    return '$%+.4f$ $[%+.4f,%+.4f]$'%(x['point'],lo,hi)
def point(k):
    return '%.4f'%c[k]['point']
omit=[x['point'] for x in d['omit'].values()]
macros=dict(ShieldBaseCI=interval(c['selective_LVG']),ShieldEqualCI=interval(c['equal_LVG']),ShieldBase=point('selective_LVG'),ShieldEqual=point('equal_LVG'),
    ShieldChange=interval(c['equal_minus_selective_LVG']),ShieldThin=interval(c['equal_minus_selective_thin_SE']),
    ShieldMol=interval(c['equal_minus_selective_mol']),NetTransfer=interval(c['selective_net_transfer']),
    UnitEscape=interval(c['selective_direct_escape']),ShieldPair=interval(d['full_only']['equal_minus_selective_LVG']),
    ShieldOmit='$%.4f$ to $%.4f$'%(min(omit),max(omit)),
    ShieldLoss='%.1f and %.1f'%tuple(100*x for x in d['lost_outer_13_18']),
    ShieldPeak='%.1f'%(100*d['lost_by_ring_13_18'][4][0]))
Path(sys.argv[2]).write_text(''.join('\\newcommand{\\%s}{%s}\n'%(k,v) for k,v in macros.items()))
