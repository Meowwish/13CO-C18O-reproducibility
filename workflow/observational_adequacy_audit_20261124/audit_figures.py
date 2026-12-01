"""Scientific audit figures, generated only inside the PBS reduction."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parent
STYLES={'no_clump_sigma2':('.5','Without clumping;2 km/s'),
        'clump_sigma1':('#2166ac','Clumping;1 km/s'),
        'clump_sigma2':('#1b7837','Clumping;2 km/s'),
        'clump_sigma4':('#b2182b','Clumping;4 km/s')}


def store(fig,name):
    for extension in ('png','pdf'):
        fig.savefig(ROOT/f'{name}.{extension}',dpi=165)
    plt.close(fig)


def draw(observed,models):
    windows=([150.,850.],[200.,800.],[300.,700.],[350.,650.])
    labels=('150–850','200–800','300–700','350–650')
    regions=([.5,2.],[2.,4.],[4.,6.],[.5,6.])
    fig,axes=plt.subplots(4,2,figsize=(12,12),sharex=True,constrained_layout=True)
    for j,region in enumerate(regions):
        for line in range(2):
            ax=axes[j,line]
            for off,color in (('original','#2166ac'),('expanded','#b2182b')):
                for degree,marker in ((0,'o'),(1,'s'),(2,'^')):
                    selected=[next((r for r in observed if r['region_kpc']==region and r['off_windows']==off
                        and r['baseline_degree']==degree and r['line_window_km_s']==window),None) for window in windows]
                    x=np.array([i+(degree-1)*.12+(0 if off=='original' else .04) for i,r in enumerate(selected) if r is not None])
                    rows=[r for r in selected if r is not None]
                    y=[r['mean_W13_W18_K_km_s'][line] for r in rows]
                    err=[1.96*r['noise_by_block_length']['8']['line_standard_errors'][line] for r in rows]
                    ax.errorbar(x,y,yerr=err,color=color,marker=marker,linestyle='none',capsize=2,
                        alpha=.8,label=f'{off} off-line windows;degree {degree}')
            ax.set(ylabel='Mean W [K km/s]',title=f'{region[0]:g}–{region[1]:g} kpc;'+('13CO' if line==0 else 'C18O'))
            ax.set_xticks(range(4),labels)
            ax.grid(alpha=.17)
    axes[0,0].legend(fontsize=6,ncol=2)
    for ax in axes[-1]:ax.set_xlabel('Integration window [LSR km/s]')
    fig.suptitle('Spectral-estimator sensitivity:all declared alternatives retained\nPost-inspection audit;pointwise block-8 residual-noise95%,not systematic-error bounds',fontsize=11)
    store(fig,'window_baseline_sensitivity')
    fig,axes=plt.subplots(1,3,figsize=(13,4.5),constrained_layout=True)
    for model,(color,label) in STYLES.items():
        for angle in (0.,90.):
            rows=[next(r for r in models if r['model']==model and r['rotation_deg']==angle and r['region_kpc']==region) for region in regions[:3]]
            x=np.array([1.25,3.,5.])
            ys=([r['known_H2_Sigma_Msun_pc2']['point'] for r in rows],
                [r['mean_W_CO_13CO_C18O'][0]['point'] for r in rows],
                [r['alpha_CO_with_model_He'] for r in rows])
            for ax,y in zip(axes,ys):
                ax.plot(x,y,color=color,marker='o',linestyle='-' if angle==0 else ':',
                    label=label if angle==0 else None)
    for ax,title,ylabel in zip(axes,('Known molecular gas','12CO prediction','Conversion factor'),
            (r'$\Sigma_{\rm H_2}$ [M$_\odot$ pc$^{-2}$]',r'Mean $W(^{12}{\rm CO})$ [K km/s]',
             r'$\alpha_{\rm CO}$ with model He [M$_\odot$ pc$^{-2}$/(K km/s)]')):
        ax.set(title=title,xlabel='Deprojected radius [kpc]',ylabel=ylabel,yscale='log')
        ax.grid(alpha=.17)
    axes[0].legend(fontsize=7)
    fig.suptitle('Same matched33arcsec apertures;common qualified direct states\nNo observed H2 comparison;unknown gas chemistry/light and physical-model uncertainty excluded',fontsize=10)
    store(fig,'matched_gas_and_alpha_CO')
