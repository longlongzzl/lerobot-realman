"""Preserve a verified upper-placement checkpoint with a separate ordinary file."""
from pathlib import Path
import fcntl
import json
import os
import shutil
import subprocess
import tempfile
from textwrap import dedent

def preserve():
    base=Path('/data4/py')
    work=base/'codex_tower_green_postlift_red_topple_s1_2222_20261127_r1'
    native=work/'artifacts/native'
    folder=base/'diag_tower_red_topple_checkpoints_2222_20261127'
    ev=json.loads(max(native.glob('evaluation_*.json')).read_bytes())
    it=ev['iteration']
    assert ev['episodes']==256 and ev['reward_version']=='tower_green_postlift_red_topple_v1'
    upper=ev['placement_counts']['both_released_good10']
    lower=ev['placement_counts']['ab_released_stable10']
    scenes=[s['physical_quality'] for s in ev['scenes']]
    def overlaps(key):
        return sum(a[0] and b[1] for s in scenes for a,b in zip(s['placement10_flags'],s[key]))
    grip=overlaps('grasp3_flags')
    lift=overlaps('stable_lift4cm10_flags')
    logs=[json.loads(x) for x in (native/'UPPER_TRAINING_EXPOSURE.jsonl').read_bytes().splitlines()]
    now=next(x['counts'] for x in logs if x['iteration']==it)
    past=next((x['counts'] for x in reversed(logs) if x['iteration']<it),{})
    sampled=next((k for k in ('stable_tower','released_top_pose','held_top_pose','within_xy20','clean_carry')
                  if now[k]>past.get(k,0)),None)
    if not (upper or ev['success'] or grip or lift or lower or sampled):
        print(json.dumps(dict(status='no_placement_event',iteration=it)))
        return
    native_cp=native/('milestone_%04d.pt'%it)
    folder.mkdir(exist_ok=True)
    with (folder/'.snapshot.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print(json.dumps(dict(status='snapshot_busy',iteration=it)))
            return
        events=[('tower',ev['success']),('upper10',upper),('screen_green_lift',lift),('screen_green_grip',grip),
                ('three_quarters_lower',lower>=192),('half_lower',lower>=128),('first_30_lower',lower>=30),('first_lower',lower)]
        label=next((name for name,count in events if count),'sampled_'+str(sampled))
        if upper or ev['success'] or grip or lift or sampled:
            label+='_%04d'%it
        receipt=folder/(label+'.json')
        if receipt.is_file():
            print(receipt.read_text())
            return

        guard="""
        import hashlib,json,sys,torch
        from model_runtime import tensor_digest
        from pathlib import Path
        p=Path(sys.argv[1]);d=torch.load(p,map_location='cpu',weights_only=False,mmap=True)
        print(json.dumps(dict(model=tensor_digest(d['agent']),step=d['model_step'],sha=hashlib.sha256(p.read_bytes()).hexdigest())))
        """
        dest=None
        probe=native_cp
        try:
            if not native_cp.is_file():
                if shutil.disk_usage(folder).free < 2*(native/'resume.pt').stat().st_size:
                    raise RuntimeError('No space for the independent diagnostic checkpoint')
                with (native/'resume.pt').open('rb') as src, tempfile.NamedTemporaryFile(dir=folder,suffix='.pt',delete=False) as draft:
                    assert os.fstat(src.fileno()).st_nlink==1
                    dest=Path(draft.name)
                    shutil.copyfileobj(src,draft,1<<20)
                    draft.flush()
                    os.fsync(draft.fileno())
                    assert os.fstat(draft.fileno()).st_nlink==1 and not os.path.samestat(os.fstat(src.fileno()),os.fstat(draft.fileno()))
                probe=dest
            p=subprocess.run(['/data4/py/baseline_validation_22/venv/bin/python','-B','-c',dedent(guard),str(probe)],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),
                cwd=work,capture_output=True,text=True,timeout=90)
            if p.returncode:
                raise RuntimeError(p.stderr[-1200:])
            d=json.loads(p.stdout.strip().splitlines()[-1])
            if d['step']!=ev['training_model_step'] or d['model']!=ev['model_digest']:
                print(json.dumps(dict(status='snapshot_window_closed',iteration=it,available_step=d['step'])))
            else:
                final=probe
                if dest:
                    final=folder/('checkpoint_%04d_%s.pt'%(it,d['sha'][:14]))
                    os.replace(dest,final)
                    dest=None
                note=dict(status='verified',iteration=it,full=ev['success'],upper10=upper,lower10=lower,
                    lower_and_green_grip=grip,lower_and_green_lift=lift,sampled_stage=sampled,sampled_totals=now,checkpoint=str(final),**d)
                with receipt.open('x') as rec:
                    json.dump(note,rec)
                print(json.dumps(note))
        finally:
            if dest is not None:
                dest.unlink(missing_ok=True)

preserve()
