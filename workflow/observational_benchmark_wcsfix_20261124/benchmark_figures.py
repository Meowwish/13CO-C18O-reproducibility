"""Linear-aperture benchmark figures;noise and model uncertainty stay distinct."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
STYLES={'no_clump_sigma2':('.5','Without clumping;2 km/s'),
        'clump_sigma1':('#2166ac','Clumping;1 km/s'),
        'clump_sigma2':('#1b7837','Clumping;2 km/s'),
        'clump_sigma4':('#b2182b','Clumping;4 km/s')}


def store(fig,name):
    fig.savefig(ROOT/(name+'.png'),dpi=165)
    fig.savefig(ROOT/(name+'.pdf'))
    plt.close(fig)


def draw(observed,models):
    x=np.array([1.25,3.,5.])
    fig,axes=plt.subplots(1,2,figsize=(11,4.7),constrained_layout=True)
    for line,ax in enumerate(axes):
        y=np.array([r['mean_W13_W18_K_km_s'][line] for r in observed[:3]])
        err=np.array([r['noise_by_block_length']['8']['line_standard_errors'][line] for r in observed[:3]])
        ax.errorbar(x,y,yerr=1.96*err,color='k',marker='s',capsize=3,label='CLAWS broad-window mean;noise95%')
        for model,(color,label) in STYLES.items():
            for angle in (0.,90.):
                rows=[next(r for r in models if r['model']==model and r['rotation_deg']==angle
                           and r['region_kpc']==obs['region_kpc']) for obs in observed[:3]]
                means=[r['mean_W13_W18_K_km_s'][line]['point'] for r in rows]
                ax.plot(x,means,color=color,marker='o',linestyle='-' if angle==0 else ':',
                        alpha=1 if angle==0 else .65,label=label if angle==0 else None)
        ax.set(xlabel='Deprojected radius [kpc]',ylabel='Mean W [K km/s]',
               title=r'$^{13}$CO(1–0)' if line==0 else r'C$^{18}$O(1–0)')
        ax.set_yscale('symlog',linthresh=.02 if line==0 else .002)
        ax.grid(alpha=.17)
        ax.legend(fontsize=7)
    fig.suptitle('33 arcsec beam;matched footprint/aperture/linear statistic\nDifferent-galaxy benchmark,not a fit. Model curves show two predeclared orientations;unknown light omitted.',fontsize=10)
    store(fig,'matched_absolute_benchmark')
    fig,ax=plt.subplots(figsize=(8,5),constrained_layout=True)
    for j,row in enumerate(observed[:3]):
        result=row['noise_by_block_length']['8']['R_13_18_Fieller']
        if result['bounded']:
            y=result['point'];lo,hi=result['interval_95']
            ax.errorbar(x[j],y,yerr=[[max(0.,y-lo)],[max(0.,hi-y)]],color='k',marker='s',capsize=3,
                        label='CLAWS ratio of means;Fieller95%' if j==0 else None)
        else:
            ax.text(x[j],.96,'Unbounded noise interval',rotation=90,ha='center',va='top',fontsize=7,transform=ax.get_xaxis_transform())
    for model,(color,label) in STYLES.items():
        for angle in (0.,90.):
            rows=[next(r for r in models if r['model']==model and r['rotation_deg']==angle
                       and r['region_kpc']==obs['region_kpc']) for obs in observed[:3]]
            y=np.array([10**r['log_R_13_18']['point'] for r in rows])
            ax.plot(x,y,color=color,marker='o',linestyle='-' if angle==0 else ':',label=label if angle==0 else None)
    ax.set(xlabel='Deprojected radius [kpc]',ylabel=r'$W(^{13}{\rm CO})/W({\rm C}^{18}{\rm O})$')
    ax.grid(alpha=.17);ax.legend(fontsize=8)
    fig.suptitle('Same ratio-of-means statistic;no rare-line S/N cut\nSWAN ratio-of-medians is a different statistic and is not overlaid',fontsize=10)
    store(fig,'matched_ratio_benchmark')
    with np.load(ROOT/'observational_spectra.npz') as data:
        v,residual=data['velocity'],data['baseline_residual']
    fig,axes=plt.subplots(4,2,figsize=(11,10),sharex=True,constrained_layout=True)
    for j,row in enumerate(observed):
        for line in range(2):
            ax=axes[j,line]
            ax.plot(v,residual[j,:,line],linewidth=.7,color='#2166ac')
            ax.axvspan(200,800,color='#d8b365',alpha=.15)
            ax.axvspan(-200,100,color='.85',alpha=.4)
            ax.axvspan(900,1150,color='.85',alpha=.4)
            ax.axhline(0,color='k',linewidth=.5)
            ax.set(ylabel='Mean temperature [K]',title=f"{row['region_kpc'][0]:g}–{row['region_kpc'][1]:g} kpc;"+('13CO' if line==0 else 'C18O'))
    for ax in axes[-1]:ax.set_xlabel('LSR velocity [km/s]')
    fig.suptitle('Aperture spectra after off-line affine baseline fit\nOrange:predeclared integration window;grey:baseline/noise windows',fontsize=10)
    store(fig,'observed_aperture_spectra')
