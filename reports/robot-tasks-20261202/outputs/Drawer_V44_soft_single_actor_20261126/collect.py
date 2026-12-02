"""Fetch measured results and verify the final count against each natural trajectory."""
import hashlib,io,json,sys,tarfile
from pathlib import Path
import numpy as np
local=Path(__file__).resolve().parent
sys.path.insert(0,str(local.parents[1]/'tmp/drawer_grasp_restore_20261114'))
from drawer_zz_ssh import run,run_python
for job in sys.argv[1:]:
    assert job.startswith('drawer_v44_soft_') and job.replace('_','').isalnum()
    dest=local/job
    dest.mkdir(exist_ok=True)
    path='/data-training/zz/claude_robot_rl/out/'+job
    script="""from pathlib import Path
import hashlib,json
w=Path(WORK); patterns=['free_*.json','free_*.npz','free_*.mp4','tail_results.json','tail_*.npz','tail_*.mp4','reward_audit.json','matched_*.mp4','matched_trace.json','cabinet_*.json','cabinet_*.npz','cabinet_*.mp4','development_*.json','health.jsonl','REGISTERED.json','COMPLETED.json','RUN_CONTRACT.json','*_actor.pt','*_actor_r*.pt','SOURCE_MANIFEST.json']
patterns+=['rail_*_force.json','rail_*_force.npz']
patterns+=['arm_*.npz','arm_*.mp4','arm_bounds.json']
fs=sorted(set(p for g in patterns for p in w.glob(g)));assert sum(p.stat().st_size for p in fs)<250*1024**2
print(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in fs}))
""".replace('Path(WORK)','Path('+repr(path)+')')
    z=run_python('zz-drawer',script.encode());z.check_returncode();files=json.loads(z.stdout)
    needed=[n for n,h in files.items() if not (dest/n).exists() or hashlib.sha256((dest/n).read_bytes()).hexdigest()!=h]
    assert all(n==Path(n).name and "'" not in n for n in needed)
    if needed:
        z=run('zz-drawer','tar czf - -C '+path+' '+' '.join("'"+n+"'" for n in needed),timeout=150);z.check_returncode()
        with tarfile.open(fileobj=io.BytesIO(z.stdout),mode='r:gz') as ar:
            for n in needed:
                data=ar.extractfile(n).read()
                assert hashlib.sha256(data).hexdigest()==files[n]
                (dest/n).write_bytes(data)
    summary={}
    paired_starts={}
    for f in dest.glob('free_*.json'):
        cases=json.loads(f.read_text());total={k:sum(v[k] for v in cases) for k in ('n','grasp','opened','released','ever','final','moved')}
        arrays=[]
        before_grasp=before_open=0
        clean_at_release=joint_home_after_release=joint_home_at_end=0
        for c in cases:
            z=np.load(dest/(f.stem+'_'+str(c['seed'])+'.npz'))
            h=z['history'];cols=z['columns'].tolist();colsidx=cols.index
            assert len(h)==c['policy_steps'] and len(h[-1])==c['n']
            assert int((h[-1,:,colsidx('hold')]>=10).sum())==c['final']
            assert not c['physical_root_fixed']
            assert np.isfinite(h).all() and np.isfinite(z['actions']).all()
            start=(z['home'],z['root'])
            reference=paired_starts.setdefault(c['seed'],start)
            for actual,expected in zip(start,reference):
                np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-6)
            moved=(h[:,:,colsidx('base')]>.010)|(h[:,:,colsidx('lift')]>.005)|(h[:,:,colsidx('angle')]>np.deg2rad(3))
            assert int(moved.any(0).sum())==c['moved']
            moved_step=np.where(moved.any(0),moved.argmax(0),len(h))
            for field in ('grasp','opened'):
                event=h[:,:,colsidx(field)].astype(bool)
                count=int((moved_step<np.where(event.any(0),event.argmax(0),len(h))).sum())
                if field=='grasp':before_grasp+=count
                else:before_open+=count
            released=h[:,:,colsidx('released')].astype(bool)
            lanes=np.flatnonzero(released.any(axis=0))
            first=released[:,lanes].argmax(axis=0)
            clean_at_release+=int((h[first,lanes,colsidx('bad')]==0).sum())
            close=released & (h[:,:,colsidx('home_error')]<=.15)
            joint_home_after_release+=int(close.any(axis=0).sum())
            joint_home_at_end+=int(close[-1].sum())
            if 'assisted' not in f.name:assert not z['switches'].any() and c['switches']==0
            arrays.append(h[-1])
        end=np.concatenate(arrays)
        total.update(moved_before_grasp=before_grasp,moved_before_open=before_open,
                     clean_at_release=clean_at_release,joint_home_after_release=joint_home_after_release,
                     joint_home_at_end=joint_home_at_end,live_grip_target_max_error_rad=max(c['live_grip_target_max_error_rad'] for c in cases))
        for name in ('base','angle','lift','rail','force','tcp','arm','rail_slide','open_force','open_rail','release_base','release_lift','release_angle'):
            if name not in cols:continue
            valid=np.ones(len(end),dtype=bool) if name in ('base','angle','lift') else end[:,colsidx('opened' if name.startswith('open_') else 'released')].astype(bool)
            v=end[valid,colsidx(name)]
            total[name+'_median_p95_max']=list(map(float,np.percentile(v,[50,95,100]))) if len(v) else []
        summary[f.stem]=total
    if (dest/'tail_results.json').exists():
        tail=json.loads((dest/'tail_results.json').read_text())
        reference=None
        for mode,c in tail.items():
            with np.load(dest/('tail_'+mode+'.npz')) as z:
                cols=z['columns'].tolist()
                valid=z['valid'];history=z['history']
                assert np.isfinite(history).all() and c['candidates']==len(valid) and c['valid']==int(valid.sum())
                assert c['final']==int((valid & (history[-1,:,cols.index('hold')]>=10)).sum())
                assert c['live_grip_target_max_error_rad']<2e-5
                if reference is None:
                    reference=(z['picks'],z['start'],valid)
                else:
                    np.testing.assert_array_equal(z['picks'],reference[0])
                    np.testing.assert_allclose(z['start'],reference[1],rtol=0,atol=1e-4)
                    np.testing.assert_array_equal(valid,reference[2])
        summary['heldout_postrelease']=tail
    if (dest/'reward_audit.json').exists():
        tested=json.loads((dest/'reward_audit.json').read_text())
        for c in tested.values():
            rr=np.asarray(c['discounted_returns'])
            assert len(rr)==c['n'] and np.isfinite(rr).all()
            np.testing.assert_allclose(rr.mean(),c['mean_discounted_return'],rtol=1e-5,atol=1e-4)
        summary['reward_audit']={k:{a:v for a,v in c.items() if a!='discounted_returns'} for k,c in tested.items()}
    (dest/'checked.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(job,{k:{a:v[a] for a in ('n','grasp','opened','released','final','moved')} for k,v in summary.items() if k.startswith('free_')})
    if 'heldout_postrelease' in summary:print('held-out',summary['heldout_postrelease'])

