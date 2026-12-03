"""Fixed four-state domain, paired factorial contrasts, and known-light loss."""
import hashlib
import json
import os
from pathlib import Path
import sys
import h5py
import numpy as np

ROOT=Path(__file__).resolve().parent
ISO=ROOT.parent
import argparse
import radial_annuli as radial


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def interval(point,score,strata,population):
    se=radial.stratified_se(score,strata,population)
    return dict(point=float(point),nominal_design_se=se,nominal_95=[float(point-1.96*se),float(point+1.96*se)])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workflow');parser.add_argument('--results',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args()
    if os.uname().nodename.startswith('gadi-'):assert os.environ.get('PBS_JOBID'),'run under PBS on Gadi'
    radial.configure(args.workflow,args.results)
    source=Path(args.results)/'variants'
    gate=json.loads((source/'control_gate.json').read_text());review=json.loads((source/'campaign_review.json').read_text())
    assert gate['passed'] and review['complete'] and review['states_missing_output']==0
    assert sha(source/'variants.npz')==review['variants_sha256']
    with h5py.File(radial.SIGMA/'sample.h5') as f:
        g=f['global'];data={k:g[k][:] for k in ('nuclei','pi','mass','stratum','population','parent_row')}
    with np.load(radial.DISK/'geometry.npz') as f:
        np.testing.assert_array_equal(f['parent_rows'],data['parent_row'])
        kernel=f['kernel'][:,0,:]
    with np.load(radial.SIGMA/'population_sigma.npz') as f:
        fid=f['values'][:2048,1,0].copy();fid_good=f['qualified'][:2048,1,0].copy()
    with np.load(source/'variants.npz') as f:
        values=f['values'].copy();good=f['qualified'].copy();attempted=f['attempted'].copy()
    assert values.shape[:2]==(2048,3) and good.shape==attempted.shape==(2048,3)
    np.testing.assert_array_equal(attempted[:,0],attempted[:,1]);np.testing.assert_array_equal(attempted[:,0],attempted[:,2])
    attempted=attempted[:,0]
    assert attempted.sum()==1836
    common=attempted & fid_good & good.all(axis=1)
    full=attempted & fid_good
    assert common.any() and np.all(np.isfinite(fid[common,6:9])) and np.all(fid[common,6:9]>0)
    all_values=np.concatenate([fid[:,None,:],values],axis=1)
    assert np.isfinite(all_values[common,:,6:9]).all() and (all_values[common,:,6:9]>0).all()
    counts=[r['original_pixels'] for r in json.loads(radial.GATE_JSON.read_text())['rows']]
    combinations=radial.combos(counts)
    regions={f'{lo:g}-{hi:g}':kernel@combinations[lo,hi] for lo,hi in radial.COARSE}
    regions['0.5-6']=kernel[:,0];regions['2-6']=kernel[:,2]
    w=data['nuclei']/data['pi'];strata=data['stratum'];population=data['population']
    labels=('fiducial','rad','dust','rad_dust')
    contrasts={'rad_at_fid_dust':np.array([-1,1,0,0]),'dust_at_fid_rad':np.array([-1,0,1,0]),
               'rad_at_variant_dust':np.array([0,0,-1,1]),'dust_at_variant_rad':np.array([0,-1,0,1]),
               'interaction':np.array([1,-1,-1,1]),'both_minus_fiducial':np.array([-1,0,0,1])}
    stats={};rows={};loss={}
    for region,k in regions.items():
        assert k.min()>-1e-10
        totals=[];scores=[];line_scores=[];rows[region]={}
        for j,label in enumerate(labels):
            part=np.where(common[:,None],all_values[:,j,6:9],0.)*(w*k)[:,None]*radial.CONVERSION
            total=part.sum(axis=0);assert (total>0).all()
            s=(part[:,1]/total[1]-part[:,2]/total[2])/np.log(10)
            value=float(np.log10(total[1]/total[2]))
            ls=part/total[None,:]/np.log(10)
            totals.append(total);scores.append(s);line_scores.append(ls)
            rows[region][label]=dict(mean_W=total.tolist(),R13_18=float(total[1]/total[2]),
                R12_13=float(total[0]/total[1]),log_R13_18=interval(value,s,strata,population))
        scores=np.stack(scores);line_scores=np.stack(line_scores);totals=np.stack(totals)
        points=np.log10(totals[:,1]/totals[:,2]);stats[region]=(points,scores)
        rows[region]['factorial_log_R13_18']={name:interval(coef@points,coef@scores,strata,population) for name,coef in contrasts.items()}
        rows[region]['factorial_log_W']={name:[interval(coef@np.log10(totals[:,line]),coef@line_scores[:,:,line],strata,population) for line in range(3)] for name,coef in contrasts.items()}
        fidpart=np.where(full[:,None],fid[:,6:9],0.)*(w*k)[:,None]*radial.CONVERSION
        total=fidpart.sum(axis=0)
        lost=fidpart[full&~common].sum(axis=0)
        loss[region]=dict(fiducial_known_light_removed_fraction=(lost/total).tolist(),
            interpretation='Known fiducial light removed by imposing all-four qualification; not a bound on unknown variant or fiducial emission.')
    p1,s1=stats['4-6'];p0,s0=stats['0.5-2'];delta=p1-p0;score=s1-s0
    radial_contrast={label:interval(delta[j],score[j],strata,population) for j,label in enumerate(labels)}
    radial_contrast['factorial']={name:interval(coef@delta,coef@score,strata,population) for name,coef in contrasts.items()}
    output=dict(complete=True,common_draws=int(common.sum()),
        attempted_draws=int(attempted.sum()),fiducial_qualified_attempted=int(full.sum()),
        fiducial_good_but_not_common=int((full&~common).sum()),per_variant_qualified=good.sum(axis=0).tolist(),
        annuli_and_apertures=rows,contrast_4_6_minus_0p5_2=radial_contrast,known_fiducial_light_domain_loss=loss,
        chemistry_calls=0,test_data_accessed=False,physical_prescription_changed=False,
        scope='Exploratory Full-only sensitivity to specified radiation/dust proxies. Same four-state domain and original design/FPC throughout. Nominal intervals are unadjusted for multiplicity, uncalibrated and exclude unknown light/model discrepancy. No causal attribution or revised fiducial approved.')
    Path(args.output).write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    print('Four-state common-domain factorial comparison complete; no new chemistry or test access.')


if __name__=='__main__':main()
