"""Download verified evidence and recompute strict final HOME counts from the held-out traces."""
from pathlib import Path
import hashlib,io,json,sys,tarfile
import numpy as np
local=Path(__file__).resolve().parent
sys.path.insert(0,str(local.parents[1]/'tmp/drawer_grasp_restore_20261114'))
from drawer_zz_ssh import run,run_python
job=sys.argv[1];assert job.startswith('drawer_v44_home_pair_20261126_r') and job.rsplit('r',1)[1].isdigit()
root='/data-training/zz/claude_robot_rl/out/'+job
remote="""from pathlib import Path
import json,hashlib
d=Path(WORK);patterns=['COMPLETED.json','REGISTERED.json','learned.json','RUN_CONTRACT.json','health.jsonl','dev_before.json','tail_final.*','*natural*.npz','*natural.json','*.mp4','absolute.pt','current_delta.pt','SOURCE_MANIFEST.json']
assert (d/'COMPLETED.json').is_file()
files=sorted(set(p for pat in patterns for p in d.glob(pat)))
assert sum(p.stat().st_size for p in files)<256*1024**2
print(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}))
""".replace('Path(WORK)','Path('+repr(root)+')')
r=run_python('zz-drawer',remote.encode());r.check_returncode();files=json.loads(r.stdout)
assert all(Path(k).name==k and "'" not in k for k in files)
r=run('zz-drawer','tar czf - -C '+root+' '+' '.join("'"+k+"'" for k in files),timeout=150)
r.check_returncode()
with tarfile.open(fileobj=io.BytesIO(r.stdout),mode='r:gz') as ar:
    assert set(ar.getnames())==set(files)
    for k,h in files.items():
        data=ar.extractfile(k).read();assert hashlib.sha256(data).hexdigest()==h
        (local/k).write_bytes(data)
learn=json.loads((local/'learned.json').read_text())
modes=('absolute','current_delta');held=learn['split_test'];half=64
h=np.load(local/'tail_final.npz')['trace'][-1]
summary={}
for i,k in enumerate(modes):
    tail=learn['held_out'][k]
    assert tail['indices']==held
    b=h[i*half:i*half+len(held)]
    assert int((b[:,5]>=10).sum())==tail['final']
    cases=json.loads((local/(k+'_natural.json')).read_text())['cases']
    assert [x['seed'] for x in cases]==[761101,761102]
    for x in cases:
        f=np.load(local/(k+'_natural_'+str(x['seed'])+'.npz'))
        hist=f['history'];assert hist.shape==(240,32,10)
        assert int((hist[-1,:,9]>=10).sum())==x['final_home']
        assert int(hist[-1,:,2].sum())==x['handoff']
        assert int(hist[-1,:,0].sum())==x['grasp']
        assert int(hist[-1,:,1].sum())==x['opened']
    summary[k]=dict(heldout=tail,full={a:sum(x[a] for x in cases) for a in ('n','grasp','opened','handoff','ever_home','final_home','reclosed','recontact','forbidden')})
for seed in [761101,761102]:
    fs=[np.load(local/(k+'_natural_'+str(seed)+'.npz')) for k in modes]
    summary['same_home_seed_'+str(seed)]=bool(np.allclose(fs[0]['home'],fs[1]['home'],rtol=0,atol=1e-5))
summary['controls_per_arm']=learn['controls_per_arm']
summary['job']=job
(local/'verified_results.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))

