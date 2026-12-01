"""Nested-aperture sensitivity figures; do not connect unbounded ratio points."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parent
STYLES={'no_clump_sigma2':('.5','Without clumping;2 km/s'),
        'clump_sigma1':('#2166ac','Clumping;1 km/s'),
        'clump_sigma2':('#1b7837','Clumping;2 km/s'),
        'clump_sigma4':('#b2182b','Clumping;4 km/s')}


def draw(observed,models):
    regions=([.5,6.],[1.,6.],[2.,6.],[3.,6.],[4.,6.])
    reference=[next(r for r in observed if r['declared_reference'] and r['region_kpc']==region) for region in regions]
    x=np.array([r[0] for r in regions])
    fig,axes=plt.subplots(2,3,figsize=(15,9),constrained_layout=True)
    for line,ax in enumerate(axes[0]):
        y=[r['mean_W_CO12_CO13_C18O_K_km_s'][line] for r in reference]
        err=[1.96*r['noise_by_block_length']['8']['line_standard_errors'][line] for r in reference]
        ax.errorbar(x,y,yerr=err,color='k',marker='s',capsize=3,label='PAWS/CLAWS;noise95%')
        for model,(color,label) in STYLES.items():
            for angle in (0.,90.):
                rows=[next(r for r in models if r['model']==model and r['rotation_deg']==angle and r['region_kpc']==region) for region in regions]
                ax.plot(x,[r['mean_W_CO12_CO13_C18O'][line]['point'] for r in rows],color=color,marker='o',
                    linestyle='-' if angle==0 else ':',label=label if angle==0 else None)
        ax.set(title=(r'$^{12}$CO(1–0)',r'$^{13}$CO(1–0)',r'C$^{18}$O(1–0)')[line],ylabel='Mean W [K km/s]')
        ax.set_yscale('symlog',linthresh=(.02,.002,.0002)[line])
    for ax,key,title in zip(axes[1],('CO12_to_13','CO12_to_18','CO13_to_18'),(r'$W_{12}/W_{13}$',r'$W_{12}/W_{18}$',r'$W_{13}/W_{18}$')):
        for j,row in enumerate(reference):
            result=row['noise_by_block_length']['8']['ratios'][key]
            if result['bounded']:
                y=result['point'];lo,hi=result['interval_95']
                ax.errorbar(x[j],y,yerr=[[max(0.,y-lo)],[max(0.,hi-y)]],color='k',marker='s',capsize=3)
            else:
                ax.text(x[j],.96,'Unbounded',rotation=90,ha='center',va='top',fontsize=7,transform=ax.get_xaxis_transform())
        for model,(color,label) in STYLES.items():
            for angle in (0.,90.):
                rows=[next(r for r in models if r['model']==model and r['rotation_deg']==angle and r['region_kpc']==region) for region in regions]
                values=np.array([r['log_ratios'][key]['point'] for r in rows])
                ax.plot(x,10**values,color=color,marker='o',linestyle='-' if angle==0 else ':')
                if model=='clump_sigma2' and angle==0:
                    limits=np.array([r['log_ratios'][key]['interval_95'] for r in rows])
                    ax.fill_between(x,10**limits[:,0],10**limits[:,1],color=color,alpha=.12,label='Model provisional95%')
        ax.set(title=title,ylabel='Ratio of aperture mean intensities')
    for ax in axes.ravel():
        ax.axvline(2.,color='k',ls='--',lw=.7,alpha=.4)
        ax.set_xlabel('Inner radius [kpc];outer radius fixed at6kpc')
        ax.grid(alpha=.17)
    axes[0,0].legend(fontsize=7)
    fig.suptitle('Disk comparison:33arcsec beam;reference300–680km/s plusaffine baseline\nNested apertures are correlated;the2kpc cut retains beam spillover. All9 spectral choices retained inJSON.',fontsize=10)
    for extension in ('png','pdf'):
        fig.savefig(ROOT/f'disk_inner_boundary.{extension}',dpi=165)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4),constrained_layout=True)
    rows=[next(r for r in models if r['model']=='clump_sigma2' and r['rotation_deg']==0 and r['region_kpc']==region) for region in regions]
    for l,label in enumerate((r'$^{12}$CO',r'$^{13}$CO',r'C$^{18}$O')):
        ax.plot(x,[r['known_line_fraction_from_true_R_lt_2_kpc'][l] for r in rows],marker='o',label=label)
    ax.set(xlabel='Inner aperture radius [kpc];outer radius6kpc',ylabel='Known line fraction from true R<2kpc',ylim=(0,1),
        title='Model-only central-emission mixing after33arcsec smoothing')
    ax.legend();ax.grid(alpha=.17)
    for extension in ('png','pdf'):
        fig.savefig(ROOT/f'central_beam_mixing.{extension}',dpi=165)
    plt.close(fig)
