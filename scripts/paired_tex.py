"""Format the paper's additional paired estimates from machine-readable results."""
import json, sys
from pathlib import Path

def generate(data):
    gl,outer=(data['native'][k] for k in ('global','outer'))
    rows=gl['responses']
    m={}
    for effect,name in [('remove_old_population','SourceRow'),('exchange_actual','ExchangeRow')]:
        entries=[]
        for field in ('Ravail','Rmol','W13','W18','R'):
            row=rows[effect][field]
            val=row['percent']
            lo,hi=row['percent_interval_95']
            if field=='Ravail' and effect=='exchange_actual':
                assert abs(val)<1e-10 and abs(hi-lo)<1e-10
                entries.append('0 (fixed)')
            else:
                n=2 if abs(val)<1 else 1
                entries.append(r'\shortstack{' + f'${val:+.{n}f}$' + r'\\' + f'$[{lo:+.{n}f},{hi:+.{n}f}]$' + '}')
        m[name]=' & '.join(entries)
    for frame,target in [(gl,1.3),(outer,3.1)]:
        changes=frame['domain_max_pp']
        assert round(max(changes.values()),1)==target
        assert max(changes[k] for k in ('exchange_actual','remove_old_population'))<.5
    d=outer['uniform_off_minus_full_dex_per_kpc']
    def fmt(row):
        a,b=row['interval_95']
        return f"${row['point']:+.4f}$ $[{a:+.4f},{b:+.4f}]$"
    m['SlopeDelta']=fmt(d)
    m['OuterExchangeSlope']=fmt(outer['paired_slopes_dex_per_kpc']['exchange_actual'])
    m['GlobalExchangeContrast']=fmt(gl['outer_minus_inner_exchange']['exchange_actual']['difference_dex'])
    for key,frame in [('InteractionGlobal',gl),('InteractionOuter',outer)]:
        m[key]=fmt(frame['interaction_dex'])
    omission=[r['Full'] for r in outer['omit_one_annulus_diagnostic'].values()]
    m['OmitRange']=f'${min(omission):.3f}$ to ${max(omission):.3f}$'
    a,b=d['interval_95']
    m['SlopeFinding']=('does not establish a difference between Full and the uniform control without exchange'
                       if a<=0<=b else 'suggests a difference between Full and the uniform control without exchange')
    z=outer['outer_minus_inner_exchange']['exchange_actual']
    for key,name in [('inner','InnerExchange'),('outer','OuterExchange')]:
        m[name]=f"{z[key]['percent']:.1f}"
    m['ExchangeContrast']=fmt(z['difference_dex'])
    for name,branch in [('FullExposure','Full'),('RemovedExposure','Source_removed'),('KnownLoss','Full')]:
        entry=gl['branches'][branch]['full_field']
        frac=(entry['excluded_share_of_individually_known_light'] if name=='KnownLoss'
              else entry['shielding_light_fraction']['outside'])
        m[name]=' and '.join(f'{100*x:.1f}' for x in frac)
    for name,row,key in [('ObsDiskContrast',data['disk']['observed_dex_by_window']['100'],'joint_noise_se'),
                         ('ModelDiskContrast',data['disk']['model_dex'],'standard_error')]:
        m[name]=f"${row['point']:.3f}\\pm{row[key]:.3f}$"
    return ''.join('\\newcommand{\\'+k+'}{'+v+'}\n' for k,v in m.items())

if __name__=='__main__':
    Path(sys.argv[2]).write_text(generate(json.loads(Path(sys.argv[1]).read_text())))
