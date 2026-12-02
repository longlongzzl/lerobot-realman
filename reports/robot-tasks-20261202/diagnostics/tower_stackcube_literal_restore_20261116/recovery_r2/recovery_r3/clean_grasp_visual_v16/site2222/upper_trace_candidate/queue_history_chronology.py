job='diag_tower_history_chronology_1230_7009_20261126'
queue='/myhome/lpy/claude_exp_queue_20261027/claude_queue'
work='/myhome/lpy/claude_exp_queue_20261027/diag_tower_history_chronology_1230_7009_20261126'
site='7009'
from pathlib import Path
import fcntl,subprocess,time,json,os,sys,shutil
w=Path(work);q=Path(queue)
sys.path.insert(0,str(q))
import unified_dispatcher as d
r=json.loads((w/'row.json').read_bytes())
assert json.loads((w/'CPU_READY.json').read_bytes())['qualified'] and r['id']==job
assert r['priority']==90 and r['require_empty_gpu'] and r['training_steps']==r['optimizer_steps']==0
assert d.verified(r) and d.storage_ok() and shutil.disk_usage(str(w)).free>r['output_ceiling_bytes']+2*10**9
status='occupied'
with (q/'queue.lock').open('a') as qlock,(Path(d.C['lease_root'])/'.unified_queue_allocation.lock').open('a') as alloc:
    fcntl.flock(qlock,fcntl.LOCK_EX);fcntl.flock(alloc,fcntl.LOCK_EX)
    path=q/'queue.jsonl';raw=path.read_bytes();rows=[json.loads(l) for l in raw.splitlines()]
    own=[j for j in rows if j['id']==job]
    if own:
        status=own[-1]['status']
    else:
        assert not (w/'artifacts/CLAIM.json').exists() and not (q/(job+'.launch.json')).exists()
        history=json.loads((q/'idle_samples.json').read_bytes()) if site=='zz' else {}
        for gpu in r['allowed_gpus']:
            if any(x.get('status') in ('queued','starting','running') and x.get('allowed_gpus')==[gpu] for x in rows):continue
            query=['nvidia-smi','--id='+str(gpu)]
            a=subprocess.check_output(query+['--query-gpu=uuid,memory.total,memory.used,memory.free,utilization.gpu','--format=csv,noheader,nounits'],universal_newlines=True)
            uid,total,used,free,util=[x.strip() for x in a.split(',')];total,used,free,util=map(int,(total,used,free,util))
            if used>2048 or util>10 or d.active_leases(gpu,uid):continue
            apps=subprocess.check_output(query+['--query-compute-apps=pid','--format=csv,noheader,nounits'],universal_newlines=True).strip()
            if apps:continue
            if site=='zz':
                samples=history.get(str(gpu),[])[-3:]
                if len(samples)!=3 or time.time()-samples[-1]['time']>65 or samples[-1]['time']-samples[0]['time']<40:continue
                if any(x['used_mib']>2048 or x['util']>10 for x in samples):continue
            check=dict(r)
            if not d.admission(check,gpu,uid,total,free,[])[0]:continue
            if site=='zz' and check.get('a6_card_class')!='empty':continue
            assert raw.endswith(b'\n')
            r.update(allowed_gpus=[gpu],preferred_gpu=gpu)
            tmp=q/(job+'.incoming');tmp.write_bytes(raw+json.dumps(r).encode()+b'\n');os.replace(str(tmp),str(path))
            status='queued';break
print(json.dumps(dict(result=status,id=job,priority=90)))
