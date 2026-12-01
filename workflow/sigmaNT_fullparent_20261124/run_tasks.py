"""Control-gated parameter pilot; checkpoints retain every completed call."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
import multiprocessing
import os
from pathlib import Path
import numpy as np
import common_diag as c
import sigma_worker


def main():
    c.require_pbs();digest=c.verify();tasks=json.loads((c.ROOT/'tasks.json').read_text())
    controls=os.environ['STAGE']=='controls'
    if controls:
        chosen=[t for t in tasks if t['partition']==-1]
        sigma_worker.initialize()
        contract=sigma_worker.interface_check(chosen[0]['raw'])
        c.save(c.ROOT/'interface_check.json',dict(passed=True,manifest_sha256=digest,**contract))
    else:
        assert os.environ['STAGE']=='solve'
        gate=json.loads((c.ROOT/'control_gate.json').read_text());assert gate['passed']and gate['manifest_sha256']==digest
        for path,sha in gate['output_hashes'].items():assert c.sha(path)==sha,path
        chosen=[t for t in tasks if t['partition']==int(os.environ['PARTITION'])]
    folder=c.ROOT/'output';folder.mkdir(exist_ok=True);todo=[]
    for task in chosen:
        path=folder/f"task{task['task_id']:04d}.json"
        if path.exists():
            old=json.loads(path.read_text());assert old['manifest_sha256']==digest and old['task_id']==task['task_id']
        elif 'reuse_path' in task:
            source_path=task['reuse_path'];assert c.sha(source_path)==task['reuse_sha256']
            row=json.loads(Path(source_path).read_text())
            for name in ('physical_case','backend','sigma_km_s','branch','clumping','role','cache_mode'):
                assert row[name]==task[name],name
            np.testing.assert_array_equal(row['raw'],task['raw'])
            provenance=dict(path=source_path,sha256=task['reuse_sha256'],
                manifest_sha256=row['manifest_sha256'],task_id=row['task_id'],strict=row['strict'])
            row.update(task);row.update(manifest_sha256=digest,reused_call=provenance)
            c.save(path,row)
        else:todo.append(task)
    if todo:
        with ProcessPoolExecutor(max_workers=min(len(chosen),int(os.environ['PBS_NCPUS'])),
                mp_context=multiprocessing.get_context('spawn'),initializer=sigma_worker.initialize)as pool:
            futures=[pool.submit(sigma_worker.solve,t)for t in todo]
            for future in as_completed(futures):
                row=future.result();row['manifest_sha256']=digest
                c.save(folder/f"task{row['task_id']:04d}.json",row)
    if controls:
        c.load_parent_solver()
        from merge_rules import agreement
        rows=[json.loads((folder/f"task{t['task_id']:04d}.json").read_text())for t in chosen]
        passed=all(r['strict']for r in rows);maximum=0.
        for r in rows:
            if not r['strict']:continue
            match,delta,_=agreement(np.array([r['values']]),np.array([r['reference']]))
            passed=passed and bool(match[0]);maximum=max(maximum,float(delta.max()))
        for i in range(0,len(rows),2):
            if not all(r['strict']for r in rows[i:i+2]):continue
            a,b=[np.array(r['chemistry'])for r in rows[i:i+2]];use=np.maximum(abs(a),abs(b))>=1e-15
            drift=float(np.max(abs(a[use]/(b[use]+1e-100)-1)))if use.any()else 0.
            match,_,_=agreement(np.array([rows[i]['values']]),np.array([rows[i+1]['values']]))
            passed=passed and bool(match[0])and drift<.001
        paths=[folder/f"task{t['task_id']:04d}.json"for t in chosen]+[c.ROOT/'interface_check.json']
        c.save(c.ROOT/'control_gate.json',dict(passed=bool(passed),manifest_sha256=digest,calls=len(rows),
            strict_calls=sum(r['strict']for r in rows),max_reference_first9_dex=maximum,
            output_hashes={str(p):c.sha(p)for p in paths}))
        assert passed,'Sigma2 controls failed;no target expansion'


if __name__=='__main__':main()
