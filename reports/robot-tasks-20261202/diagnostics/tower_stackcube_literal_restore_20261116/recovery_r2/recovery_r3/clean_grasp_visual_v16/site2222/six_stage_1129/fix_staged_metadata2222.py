from pathlib import Path
import sys,json,hashlib,fcntl,os
w=Path('/data4/py/codex_tower_open_plateau_ppo_s1_2222_20261130_r2')
q=Path('/data4/py/claude_queue');sys.path.insert(0,str(q))
import ops14c_dispatcher as d
def save(n,x):
    p=w/n;t=w/(n+'.prelaunch.tmp');t.write_text(json.dumps(x,indent=2)+'\n');os.replace(t,p)
def digest(n):return hashlib.sha256((w/n).read_bytes()).hexdigest()
with (q/'queue.lock').open('a') as f:
    fcntl.flock(f,fcntl.LOCK_EX)
    s=json.loads((w/'LONG_SPEC.json').read_bytes());r=json.loads((w/'row.json').read_bytes());p=json.loads((w/'SOURCE_SHA256.json').read_bytes())
    assert d.verified(r) and s['id']==r['id'] and all(json.loads(l)['id']!=s['id'] for l in (q/'queue.jsonl').read_bytes().splitlines())
    assert not (w/'GUARD_CLAIM.json').exists()
    s['external_metadata_directories']=[str(Path(d.C['lease_root'])/('gpu%d_queue_%s'%(g,s['id']))) for g in s['allowed_gpus']]
    save('LONG_SPEC.json',s);p['LONG_SPEC.json']=digest('LONG_SPEC.json');save('SOURCE_SHA256.json',p)
    r['transfer_manifest'].update({'LONG_SPEC.json':p['LONG_SPEC.json'],'SOURCE_SHA256.json':digest('SOURCE_SHA256.json')})
    assert d.verified(r)
    save('row.json',r)
print(json.dumps(dict(verified=True,site='2222',lease_root=d.C['lease_root'])))
