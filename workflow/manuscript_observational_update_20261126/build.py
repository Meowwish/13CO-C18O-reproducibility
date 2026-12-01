"""PBS-only paper assembly from frozen reviewed direct-reference tables."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import numpy as np
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
ISO=ROOT.parent
REF=ISO/'conditional_reference_20261124'
DISK=ISO/'disk_only_benchmark_envfix_20261124'
BRIDGE=ISO/'observational_bridge_unitfix_20261125'
AUDIT=ISO/'observational_bridge_audit_20261125'
BRANCHES=('Full','Source_removed','Actual_exchange_off','Uniform_exchange_on','Uniform_exchange_off')
LABELS=('Full','Source removed','Actual, exchange off','Uniform, exchange on','Uniform, exchange off')
COLORS=('#1b7837','#762a83','#2166ac','#e08214','#b2182b')
TEX_TREE=(ISO/'paper_data_availability_20261109/tex_dependencies/tree').resolve()


def tex_environment():
    env=dict(os.environ)
    env.update(TEXMFHOME=str(TEX_TREE),TEXMFVAR=str(ROOT/'tex_var'),TEXMFCONFIG=str(ROOT/'tex_config'))
    return env


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def save(name,value):
    (ROOT/name).write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')


def load(path):
    return json.loads(Path(path).read_text())


def decode_diagnostic(raw):
    """Keep TeX font bytes visible without allowing decoding to abort a build."""
    return raw.decode('utf-8',errors='backslashreplace')


def select(rows,**keys):
    found=[r for r in rows if all(r[k]==v for k,v in keys.items())]
    assert len(found)==1,keys
    return found[0]


def aligned_observations():
    result=[]
    for row in load(BRIDGE/'stacking_results.json')['rows']:
        if row.get('method')=='CO10_velocity_aligned' and row['beam_arcsec']==33.:
            row=dict(row,declared_reference=(row['baseline_degree']==1 and row['integration_window_km_s']==[-50.,50.]))
            result.append(row)
    replay=load(AUDIT/'independent_replay.json')
    assert replay['passed'] and replay['point_estimates']==112
    assert all(row['identical'] for row in replay['footprint'])
    return result


def manuscript_numbers(profiles,controls,slopes,sfr,observed,models):
    full=select(profiles,cohort='global',branch='Full',region='full_field')
    source=select(profiles,cohort='global',branch='Source_removed',region='full_field')
    uniform=select(profiles,cohort='global',branch='Uniform_exchange_off',region='full_field')
    effects={name:select(controls,cohort='global',region='full_field',domain='five_branch_common',effect=name)
        for name in ('remove_old_population','exchange_actual','exchange_uniform','actual_minus_uniform_on')}
    outer={b:select(slopes,branch=b)['outer_8_15_slope_dex_kpc'] for b in ('Full','Uniform_exchange_off')}
    obs=select(observed,declared_reference=True,region_kpc=[2.,6.])
    model=select(models,model='clump_sigma2',rotation_deg=0.,region_kpc=[2.,6.])
    numbers={}
    evidence={}
    def add(name,value,formatting,table,locator):
        numbers[name]=format(value,formatting)
        evidence[name]=dict(value=float(value),printed=numbers[name],table=str(table),locator=locator)
    add('RFull',10**full['log_R_W']['point'],'.2f',REF/'profiles.json','global/Full/full_field/log_R_W')
    add('RRemoved',10**source['log_R_W']['point'],'.2f',REF/'profiles.json','global/Source_removed/full_field/log_R_W')
    for prefix,key in (('Source','remove_old_population'),('Exchange','exchange_actual')):
        r=effects[key]
        add(prefix+'Percent',abs(r['percent_response']),'.1f',REF/'controls.json',key+'/percent_response(magnitude)')
        for suffix,v in zip(('Lo','Hi'),r['percent_interval_95']):
            add(prefix+suffix,v,'.1f',REF/'controls.json',key+'/percent_interval_95')
    for name,key in (('UniformExchangePercent','exchange_uniform'),('PatternPercent','actual_minus_uniform_on')):
        add(name,effects[key]['percent_response'],'.1f',REF/'controls.json',key+'/percent_response')
    for prefix,branch in (('OuterFull','Full'),('OuterUniform','Uniform_exchange_off')):
        r=outer[branch]
        add(prefix,r['point'],'.3f',REF/'radial_covariance_and_shapes.json',branch+'/outer_8_15_slope_dex_kpc/point')
        for suffix,v in zip(('Lo','Hi'),r['interval_95']):
            add(prefix+suffix,v,'.3f',REF/'radial_covariance_and_shapes.json',branch+'/outer_8_15_slope_dex_kpc/interval_95')
    for name,key in (('UniformMol','log_R_molecular'),('UniformAvail','log_R_availability'),('UniformLine','log_R_W')):
        add(name,10**uniform[key]['point'],'.2f',REF/'profiles.json','global/Uniform_exchange_off/full_field/'+key)
    for name,window in (('SFRFullOne',1),('SFRFullTen',10)):
        row=select(sfr,branch='Full',conditioning='radius_only',window_Myr=window)
        add(name,row['slope_dex_per_dex']['point'],'.3f',REF/'SFR_controls.json',f'Full/radius_only/{window}Myr')
    for name,line in (('DeficitTwelve',0),('DeficitThirteen',1)):
        value=obs['mean_W'][line]/model['mean_W_CO12_CO13_C18O'][line]['point']
        add(name,value,'.1f',BRIDGE/'stacking_results.json',f'2-6kpc/aligned100km_s/observeddividedbymodel/clump_sigma2/rotation0/line{line}')
        evidence[name]['supporting_tables']=[str(BRIDGE/'stacking_results.json'),str(DISK/'model_three_line_profiles.json')]
    for name,line in (('CenterTwelve',0),('CenterThirteen',1),('CenterEighteen',2)):
        add(name,100*model['known_line_fraction_from_true_R_lt_2_kpc'][line],'.2f',DISK/'model_three_line_profiles.json',f'2-6kpc/clump_sigma2/rotation0/centralfraction/line{line}')
    add('DiskModelTwelveThirteen',10**model['log_ratios']['CO12_to_13']['point'],'.2f',DISK/'model_three_line_profiles.json','2-6kpc/clump_sigma2/rotation0/CO12_to_13')
    add('DiskObsTwelveThirteen',obs['noise_by_block_length']['4']['ratios']['CO12_to_13']['point'],'.2f',BRIDGE/'stacking_results.json','2-6kpc/aligned100km_s/affine/block4/CO12_to_13')
    assert outer['Full']['interval_95'][0]>0 and outer['Uniform_exchange_off']['interval_95'][0]<0
    assert obs['noise_by_block_length']['4']['ratios']['CO13_to_18']['bounded']
    for row in sfr:
        if row['conditioning']=='NH_125pc' or row['branch']=='Uniform_exchange_off':
            lo,hi=row['slope_dex_per_dex']['interval_95']
            assert lo<=0<=hi,row
    for name,key in (('DiskModelThirteenEighteen','CO13_to_18'),):
        add(name,10**model['log_ratios'][key]['point'],'.2f',DISK/'model_three_line_profiles.json','2-6kpc/clump_sigma2/rotation0/'+key)
    add('DiskObsThirteenEighteen',obs['noise_by_block_length']['4']['ratios']['CO13_to_18']['point'],'.2f',BRIDGE/'stacking_results.json','33arcsec/2-6kpc/100km_s/affine/block4/CO13_to_18')
    gas=select(load(BRIDGE/'model_gas_decomposition.json')['rows'],model='clump_sigma2',rotation_deg=0.,region_kpc=[2.,6.])
    add('DiskModelAlpha',gas['alpha_CO_with_model_He'],'.2f',BRIDGE/'model_gas_decomposition.json','clump_sigma2/rotation0/2-6kpc/alpha_CO_with_model_He')
    add('DiskModelMolSigma',gas['known_molecular_gas_with_model_He_Sigma_sky']['point'],'.2f',BRIDGE/'model_gas_decomposition.json','clump_sigma2/rotation0/2-6kpc/Sigma_mol_sky_with_model_He')
    add('DiskModelHighPercent',100*(10**model['log_ratios']['CO13_to_18']['point']/obs['noise_by_block_length']['4']['ratios']['CO13_to_18']['point']-1),'.0f',BRIDGE/'stacking_results.json','ratio_of_model_and_observed_point_ratios_percent')
    macros='\n'.join('\\newcommand{\\'+name+'}{'+value+'}' for name,value in numbers.items())+'\n'
    (ROOT/'numbers.tex').write_text(macros)
    save('CLAIM_EVIDENCE.json',dict(numeric_macros=evidence,
        scope='Nativeglobalfive-common1904/outer1911andobservationalFull1875areseparateestimands. Cross-bin/pairedcovariance retained. No literal13C/18O versusavailability confusion.',
        all_NH_and_Uniform_off_SFR_intervals_contain_zero=True,
        observed_disk_C18O_Fieller_reference_bounded=True,
        observational_systematic_uncertainties_included=False,
        exact_observation_model_footprints_verified=True))
    lines=[r'\begin{tabular}{lrrrr}',r'\hline',
        r'State & $\mathcal{N}_{13\rm C}/\mathcal{N}_{18\rm O}$ & $R_{\rm avail}$ & $R_{\rm mol}$ & $R_{13/18}$ \\',r'\hline']
    for branch,label in zip(BRANCHES,LABELS):
        row=select(profiles,cohort='global',branch=branch,region='full_field')
        values=[10**row[k]['point'] for k in ('log_literal_elemental_13C_to_18O','log_R_availability','log_R_molecular','log_R_W')]
        lines.append(label+' & '+' & '.join(f'{v:.3f}' for v in values)+r' \\')
    lines+=[r'\hline',r'\end{tabular}']
    (ROOT/'global_table.tex').write_text('\n'.join(lines)+'\n')
    lines=[r'\begin{tabular}{lrr}',r'\hline',r'Observable & PAWS/CLAWS [noise 95\%] & Model [nominal sampling 95\%] \\',r'\hline']
    for l,label in enumerate((r'$W_{12}$',r'$W_{13}$',r'$W_{18}$')):
        value=obs['mean_W'][l]
        error=1.96*obs['noise_by_block_length']['4']['line_standard_errors'][l]
        measurement=f'{value:.3f} [{value-error:.3f}, {value+error:.3f}]'
        result=model['mean_W_CO12_CO13_C18O'][l]
        lo,hi=result['interval_95']
        prediction=f"{result['point']:.4f} [{lo:.4f}, {hi:.4f}]"
        lines.append(label+f' & {measurement} & {prediction}'+r' \\')
    for key,label in (('CO12_to_13',r'$W_{12}/W_{13}$'),('CO13_to_18',r'$W_{13}/W_{18}$')):
        measurement=obs['noise_by_block_length']['4']['ratios'][key]
        if measurement['bounded']:
            lo,hi=measurement['interval_95']
            result=f"{measurement['point']:.2f} [{lo:.2f}, {hi:.2f}]"
        else:
            result='Unbounded interval'
        prediction=model['log_ratios'][key]
        lo,hi=[10**x for x in prediction['interval_95']]
        lines.append(label+f" & {result} & {10**prediction['point']:.2f} [{lo:.2f}, {hi:.2f}]"+r' \\')
    lines+=[r'\hline',r'\end{tabular}']
    (ROOT/'disk_table.tex').write_text('\n'.join(lines)+'\n')


def store(fig,name):
    for extension in ('png','pdf'):
        fig.savefig(ROOT/'figs'/f'{name}.{extension}',dpi=180)
    plt.close(fig)


def arrays(rows,key):
    point=np.array([r[key]['point'] for r in rows])
    bounds=np.array([r[key]['interval_95'] for r in rows])
    return 10**point,10**bounds[:,0],10**bounds[:,1]


def plot_reference(profiles,sfr):
    plt.rcParams.update({'font.size':12,'axes.labelsize':12,'legend.fontsize':11,'axes.titlesize':12,
        'xtick.labelsize':11,'ytick.labelsize':11})
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for ax,cohort,ids in zip(axes,('global','outer'),(range(1,8),range(8,15))):
        for branch,label,color in zip(BRANCHES,LABELS,COLORS):
            rows=[select(profiles,cohort=cohort,branch=branch,region=f'annulus_{j}_{j+1}') for j in ids]
            y,lo,hi=arrays(rows,'log_R_W');x=np.array(list(ids))+.5
            ax.plot(x,y,color=color,marker='o',ms=4,label=label)
            ax.fill_between(x,lo,hi,color=color,alpha=.09)
        ax.set(xlabel='Radius [kpc]',ylabel=r'$R_{13/18}$',title='Inner disc' if cohort=='global' else 'Outer disc')
        ax.grid(alpha=.15)
    axes[0].legend()
    store(fig,'radial')
    fig,axes=plt.subplots(2,2,figsize=(10,6.4),constrained_layout=True)
    for i,(branch,label) in enumerate((('Full','Full'),('Uniform_exchange_off','Uniform isotopes, exchange off'))):
        for ax,cohort,ids in zip(axes[i],('global','outer'),(range(1,8),range(8,15))):
            rows=[select(profiles,cohort=cohort,branch=branch,region=f'annulus_{j}_{j+1}') for j in ids]
            for key,color,name in (('log_R_availability','#756bb1','Isotope availability'),('log_R_molecular','#e08214','Molecular number'),('log_R_W','#2166ac','Intensity')):
                y,lo,hi=arrays(rows,key);x=np.array(list(ids))+.5
                ax.plot(x,y,color=color,marker='o',ms=4,label=name)
                ax.fill_between(x,lo,hi,color=color,alpha=.10)
            ax.set(xlabel='Radius [kpc]',ylabel='Ratio',title=label+(': inner disc' if cohort=='global' else ': outer disc'))
            ax.grid(alpha=.15)
    axes[0,0].legend()
    store(fig,'chain')
    fig,axes=plt.subplots(1,2,figsize=(10,4.3),sharey=True,constrained_layout=True)
    ticks=('Full','Source\nremoved','Actual\nexchange\noff','Uniform\nexchange\non','Uniform\nexchange\noff')
    for ax,method,title in zip(axes,('radius_only','NH_125pc'),('Radius controlled','Radius and gas column controlled')):
        for window,color,shift in ((1,'#2166ac',-.10),(10,'#b2182b',.10)):
            for j,branch in enumerate(BRANCHES):
                r=select(sfr,branch=branch,conditioning=method,window_Myr=window)['slope_dex_per_dex']
                y=r['point'];lo,hi=r['interval_95']
                ax.errorbar(j+shift,y,yerr=[[y-lo],[hi-y]],marker='o',ms=4,color=color,capsize=3,label=f'{window} Myr' if j==0 else None)
        ax.axhline(0,color='k',lw=.8)
        ax.set_xticks(range(5),ticks,fontsize=10)
        ax.set(title=title,ylabel=r'$\Delta\log R_{13/18}/\Delta\log\Sigma_{\rm SFR}$')
        ax.grid(axis='y',alpha=.15);ax.legend()
    store(fig,'sfr')


def compile_paper():
    def run(args):
        result=subprocess.run(args,cwd=ROOT,env=tex_environment(),capture_output=True)
        prefix=args[0]+'_'+str(compile_paper.index)
        (ROOT/(prefix+'.stdout.bin')).write_bytes(result.stdout)
        (ROOT/(prefix+'.stderr.bin')).write_bytes(result.stderr)
        stdout,stderr=decode_diagnostic(result.stdout),decode_diagnostic(result.stderr)
        (ROOT/(prefix+'.stdout')).write_text(stdout+'\n'+stderr)
        compile_paper.index+=1
        assert result.returncode==0,(args,stdout[-3000:],stderr[-1000:])
    command=['pdflatex','-interaction=nonstopmode','-halt-on-error','-jobname=main',
        r'\pdfmapfile{+newtx.map}\pdfmapfile{+txfonts.map}\pdfmapfile{+boondox.map}\input{main.tex}']
    run(command)
    run(['bibtex','main'])
    for _ in range(3):
        run(command)
    log=decode_diagnostic((ROOT/'main.log').read_bytes())
    assert not re.search(r'undefined|multiply defined|Rerun to get cross-references right',log,re.I),log[-3000:]
    bbl=decode_diagnostic((ROOT/'main.bbl').read_bytes());assert '\\bibitem' in bbl
    save('typesetting_review.json',dict(compiled=True,undefined_or_multiple_references=False,
        overfull_boxes=re.findall(r'Overfull \\[hv]box[^\n]*',log),
        pages=re.findall(r'Output written on main.pdf \((\d+) pages',log),
        diagnostic_policy='Rawstdout/stderrbytespreserved;UTF8withbackslashreplacefordisplayandloginspection;exitstatuscheckedindependently.',
        compilation_is_not_visual_inspection=True,publication_ready=False))


compile_paper.index=0


def main():
    assert int(os.environ.get('PBS_NCPUS','0'))>0
    manifest=load(ROOT/'manifest.json')
    for path,digest in manifest['hashes'].items():
        assert sha(path)==digest,path
    profiles=load(REF/'profiles.json')['rows'];controls=load(REF/'controls.json')['rows']
    slopes=load(REF/'radial_covariance_and_shapes.json')['outer_slopes'];sfr=load(REF/'SFR_controls.json')['rows']
    observed=aligned_observations();models=load(DISK/'model_three_line_profiles.json')['rows']
    manuscript_numbers(profiles,controls,slopes,sfr,observed,models)
    previous=ISO/'manuscript_release_candidate_20261125'
    assert sha(ROOT/'global_table.tex')==sha(previous/'global_table.tex')
    def macros(path):
        return dict(re.findall(r'\\newcommand\{\\(\w+)\}\{([^}]+)\}',path.read_text()))
    old,new=macros(previous/'numbers.tex'),macros(ROOT/'numbers.tex')
    changed_observational={'DeficitTwelve','DeficitThirteen','DiskObsTwelveThirteen'}
    assert all(new[key]==value for key,value in old.items() if key not in changed_observational)
    plot_reference(profiles,sfr)
    for name in ('radial','chain','sfr'):
        assert sha(ROOT/'figs'/f'{name}.png')==sha(previous/'figs'/f'{name}.png'),name
    sys.path.insert(0,str(ROOT))
    import disk_publication
    disk_publication.ROOT=ROOT/'figs'
    disk_publication.draw(observed,models)
    for extension in ('png','pdf'):
        (ROOT/'figs'/f'disk_inner_boundary.{extension}').rename(ROOT/'figs'/f'disk.{extension}')
    compile_paper()
    paths=[ROOT/name for name in ('numbers.tex','global_table.tex','disk_table.tex','CLAIM_EVIDENCE.json','typesetting_review.json','main.pdf','main.bbl','main.log')]+list((ROOT/'figs').glob('*'))
    save('review.json',dict(complete=True,manifest_sha256=sha(ROOT/'manifest.json'),
        output_hashes={str(p):sha(p) for p in paths},paper_is_review_draft=True,
        old_paper_overwritten=False,cloud_integrations=0,surrogate_training=False,
        publication_ready=False,reproducibility_release_updated=False))
    print('Direct-reference revision built from reviewed source tables;visual and release review pending.',flush=True)


if __name__=='__main__':main()
