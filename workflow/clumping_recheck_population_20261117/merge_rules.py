"""Conservative trial overlay; incomplete temperature scans never add labels."""
import numpy as np


def agreement(a,b):
    left,right=a[:,:9],b[:,:9];d=np.full_like(left,np.inf)
    zero=(left==0)&(right==0)
    use=(left!=0)&(np.sign(left)==np.sign(right))&np.isfinite(left)&np.isfinite(right)
    d[zero]=0.;d[use]=np.abs(np.log10(np.abs(left[use]/right[use])))
    ratio=d[:,7]+d[:,8]
    positive=np.all(a[:,7:9]>0,axis=1)&np.all(b[:,7:9]>0,axis=1)
    ratio[positive]=np.abs(np.log10(a[positive,7]/a[positive,8])-np.log10(b[positive,7]/b[positive,8]))
    return (d.max(axis=1)<=.001)&(ratio<=.001),d,ratio


def overlay(base,ids,reason,values,valid,incomplete,ambiguous):
    """Keep failures unknown; never average conflicts or change fixed controls."""
    old=base['qualified'][ids];controls=reason==8;target=~controls
    strict=valid&~incomplete
    agrees,d,dr=agreement(values[:,0],values[:,1])
    cross_conflict=valid.all(axis=1)&~agrees
    old_conflict=np.zeros(len(ids),bool)
    for k in range(2):
        match,_,_=agreement(values[:,k],base['values'][ids])
        old_conflict |= old&valid[:,k]&~match
    reject=target&(cross_conflict|old_conflict|ambiguous.any(axis=1))
    chosen=np.where(strict[:,1],1,0)
    promote=target&strict.any(axis=1)&~reject
    result=base['values'].copy();good=base['qualified']&base['complete_scan']
    common=base['common_agreement'].copy()&good
    rows=np.arange(len(ids))
    result[ids[promote]]=values[rows[promote],chosen[promote]]
    good[ids[promote]]=True
    good[ids[reject]]=False
    # Independent agreement with a historical one-backend reference also counts.
    # This flag records numerical agreement, not two complete temperature scans.
    historical=base['backend_evidence'][ids]
    independent=promote&(valid.all(axis=1)|(old&((strict[:,1]&historical[:,0])|(strict[:,0]&historical[:,1]))))
    common[ids[independent]]=True
    common &= good;result[~good]=np.nan
    return dict(values=result,qualified=good,common_agreement=common,
        strict=strict,promoted=promote,rejected=reject,
        cross_integrator_conflict=cross_conflict,old_reference_conflict=old_conflict,
        newly_recovered=promote&~old,
        old_incomplete_restored=promote&old&~base['complete_scan'][ids],
        chosen_integrator=chosen)
