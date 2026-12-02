"""Expose the native, completed PPO iteration health to ZZ's serial-start gate."""
import json,math,hashlib,os,fcntl
from pathlib import Path
import sys
q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16')
job='ours_tower_red_center_distance_s1_zz_20261202_r1'
w=q.parent/job
sys.path.insert(0,str(q))
import unified_dispatcher as d
def enc(v):return (json.dumps(v,indent=2)+'\n').encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def put(p,b):
    tmp=p.with_name(p.name+'.health-publish')
    with tmp.open('xb') as f:f.write(b)
    tmp.chmod(p.stat().st_mode & 0o777)
    os.replace(tmp,p)
with (q/'queue.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    queue=q/'queue.jsonl'
    lines=queue.read_bytes().splitlines(keepends=True)
    i,=[i for i,l in enumerate(lines) if json.loads(l)['id']==job]
    row=json.loads(lines[i])
    assert row['status']=='queued' and d.verified(row) and not (q/(job+'.launch.json')).exists()
    p=w/'tower_io.py';src=p.read_text()
    marker='  p=self.native/name;'
    assert src.count(marker)==1
    body="""  if name == 'health.jsonl':
   # The dispatcher reads the last three completed, finite PPO updates.
   import math
   with (self.native/'original_stack_stats.jsonl').open('rb') as stats:
    stats.seek(0,2)
    stats.seek(max(0,stats.tell()-16384))
    last=json.loads(stats.read().splitlines()[-1])
   metrics=[last.get(k) for k in ('rollout_value_absmax','return_absmax','grad_actor','grad_critic')]
   healthy=(value['iteration']==last.get('iteration') and value['model_step']>0
            and value['actual_updates_this_iteration']>0
            and all(isinstance(x,(float,int)) and math.isfinite(x) for x in metrics))
   value=dict(value,healthy=healthy)
"""
    patched=src.replace(marker,body+marker).encode()
    compile(patched,str(p),'exec')
    sp=w/'LONG_SPEC.json';hp=w/'SOURCE_SHA256.json';rp=w/'row.json'
    s,pins,r=[json.loads(x.read_bytes()) for x in (sp,hp,rp)]
    assert r['transfer_manifest']==row['transfer_manifest']
    link=w/'health.jsonl'
    dest=w/'artifacts/native/health.jsonl'
    assert not link.exists() and not link.is_symlink()
    s['readonly_links'][str(link)]=str(dest)
    s['payload_pins'][p.name]=sha(patched)
    files={p:patched,sp:enc(s)}
    for path,data in files.items():pins[path.name]=sha(data)
    files[hp]=enc(pins)
    for path,data in files.items():
        for item in (row,r):item['transfer_manifest'][path.name]=sha(data)
    lines[i]=json.dumps(row).encode()+b'\n'
    files[rp]=enc(r);files[queue]=b''.join(lines)
    before={path:path.read_bytes() for path in files}
    try:
        link.symlink_to(dest.relative_to(w))
        for path,data in files.items():put(path,data)
        assert d.verified(row) and link.resolve()==dest
    except BaseException:
        for path,data in before.items():put(path,data)
        if link.is_symlink():link.unlink()
        raise
print(json.dumps(dict(job=job,health_path=str(link),source=str(dest))))
