"""Candidate manuscript figures from one direct physical reference."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parent
BRANCHES=('Full','Source_removed','Actual_exchange_off','Uniform_exchange_on','Uniform_exchange_off')
LABELS=('Full','SLUG only','Actual, exchange off','Uniform, exchange on','Uniform, exchange off')
COLORS=('#1b7837','#762a83','#2166ac','#e08214','#b2182b')


def store(fig,name):
    for extension in ('png','pdf'):fig.savefig(ROOT/f'{name}.{extension}',dpi=165)
    plt.close(fig)


def ratio_values(rows,key):
    y=[];lo=[];hi=[]
    for r in rows:
        result=r[key]
        if result['point'] is None:
            y.append(np.nan);lo.append(np.nan);hi.append(np.nan)
        else:
            y.append(10**result['point']);lo.append(10**result['interval_95'][0]);hi.append(10**result['interval_95'][1])
    return np.array(y),np.array(lo),np.array(hi)


def draw(profiles,controls,slopes,sfr):
    fig,axes=plt.subplots(1,2,figsize=(12,4.7),constrained_layout=True)
    for ax,cohort,radii in zip(axes,('global','outer'),(range(1,8),range(8,15))):
        for branch,label,color in zip(BRANCHES,LABELS,COLORS):
            rows=[next(r for r in profiles if r['cohort']==cohort and r['branch']==branch and r['region']==f'annulus_{j}_{j+1}') for j in radii]
            y,lo,hi=ratio_values(rows,'log_R_W');x=np.array(list(radii))+.5
            ax.plot(x,y,marker='o',color=color,label=label)
            ax.fill_between(x,lo,hi,color=color,alpha=.10)
        ax.set(xlabel='Radius [kpc]',ylabel=r'$W(^{13}{\rm CO})/W({\rm C}^{18}{\rm O})$',title='Inner disc' if cohort=='global' else 'Outer disc')
        ax.grid(alpha=.17)
    axes[0].legend(fontsize=8)
    fig.suptitle('Clumping;2 km/s;five controls on the same solved sample and projection\nPointwise nominal sampling intervals;unknown emission and physical errors excluded. Separate probability samples.',fontsize=10)
    store(fig,'five_branch_radial_reference')
    fig,axes=plt.subplots(1,2,figsize=(12,4.7),constrained_layout=True)
    for ax,cohort,radii in zip(axes,('global','outer'),(range(1,8),range(8,15))):
        for branch,style,name in (('Full','-','Full'),('Uniform_exchange_off','--','Uniform, exchange off')):
            rows=[next(r for r in profiles if r['cohort']==cohort and r['branch']==branch and r['region']==f'annulus_{j}_{j+1}') for j in radii]
            for key,color,label in (('log_R_availability','#756bb1','Isotope availability'),('log_R_molecular','#e08214','Molecular number'),('log_R_W','#2166ac','Brightness')):
                y,_,_=ratio_values(rows,key)
                ax.plot(np.array(list(radii))+.5,y,color=color,linestyle=style,marker='o',label=f'{name}: {label}')
        ax.set(xlabel='Radius [kpc]',ylabel='Ratio',title='Inner disc' if cohort=='global' else 'Outer disc')
        ax.grid(alpha=.17)
    axes[0].legend(fontsize=6.8,ncol=2)
    fig.suptitle('Isotope availability, molecular content and emission under one direct reference\nAvailability=(13C/12C)(16O/18O),not literal13C/18O. Full covariance and adjacent contrasts supplied separately.',fontsize=10)
    store(fig,'isotope_to_emission_reference')
    effects=('remove_old_population','exchange_actual','exchange_uniform','actual_minus_uniform_on','actual_minus_uniform_off')
    names=('Remove old-population contribution','Exchange: actual isotopes','Exchange: uniform isotopes','Actual/uniform: exchange on','Actual/uniform: exchange off')
    fig,axes=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
    for ax,cohort,region in zip(axes,('global','outer'),('full_field','outer_8_15')):
        for j,effect in enumerate(effects):
            r=next(r for r in controls if r['cohort']==cohort and r['effect']==effect and r['region']==region and r['domain']=='five_branch_common')
            y=r['percent_response'];lo,hi=r['percent_interval_95']
            ax.errorbar(y,j,xerr=[[y-lo],[hi-y]],color=COLORS[j],marker='o',capsize=3)
        ax.axvline(0,color='k',linewidth=.7)
        ax.set_yticks(range(5),names if cohort=='global' else ['']*5)
        ax.set(xlabel='Change in brightness ratio [%]',title='Full 30 kpc field' if cohort=='global' else 'Outer 8–15 kpc')
        ax.grid(axis='x',alpha=.17)
    fig.suptitle('Paired interventions:identical gas distribution,common projection and solved domain\nNominal sampling95%;adopted yields,shielding,thermal model andunknown emission remain limitations',fontsize=10)
    store(fig,'paired_intervention_reference')
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),sharey=True,constrained_layout=True)
    for ax,method,title in zip(axes,('radius_only','NH_125pc'),('Conditioned on radius','Conditioned on radius and gas column')):
        for window,color,shift in ((1,'#2166ac',-.10),(10,'#b2182b',.10)):
            for j,branch in enumerate(BRANCHES):
                r=next(r for r in sfr if r['branch']==branch and r['window_Myr']==window and r['conditioning']==method)['slope_dex_per_dex']
                if r['point'] is None:continue
                y=r['point'];lo,hi=r['interval_95']
                ax.errorbar(j+shift,y,yerr=[[y-lo],[hi-y]],marker='o',color=color,capsize=3,label=f'{window} Myr' if j==0 else None)
        ax.axhline(0,color='k',linewidth=.7)
        ax.set_xticks(range(5),LABELS,rotation=25,ha='right')
        ax.set(title=title,ylabel=r'$\Delta\log R_{13/18}/\Delta\log\Sigma_{\rm SFR}$')
        ax.grid(axis='y',alpha=.17);ax.legend(fontsize=8)
    fig.suptitle('SFR associations in the common five-control direct sample\nConditioning is not a causal intervention. Provisional sampling intervals;fixed-covariate/model/unknown-light errors excluded.',fontsize=10)
    store(fig,'SFR_control_reference')
    assert len(slopes)==5
