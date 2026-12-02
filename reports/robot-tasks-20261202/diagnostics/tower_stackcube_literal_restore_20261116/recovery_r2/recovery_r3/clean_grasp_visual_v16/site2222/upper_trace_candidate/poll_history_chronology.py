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
from pathlib import Path
import json,subprocess,os
art=w/'artifacts'
with (q/'queue.jsonl').open() as stream:
    row=next((v for v in map(json.loads,stream) if v['id']==job),{})
out=dict(job=job,status=row.get('status','occupied'),rc=row.get('exit_code'),gpu=row.get('gpu'))
if (art/'REPORT.json').is_file():
    out['recorded']=len(json.loads((art/'REPORT.json').read_bytes())['scenes'])
if out['status']=='completed':
    assert out['rc']==0
    p=subprocess.run([r['python'],'-B','-c',"import hashlib,json,sys\nfrom pathlib import Path\nimport numpy as np\nd=Path(sys.argv[1]);work=d.parent\nread=lambda p:json.loads(p.read_bytes())\nsha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()\nspec=read(work/'recipe.json')\nformal=read(Path(spec['task'])/'artifacts/native/evaluation_1230.json')\nreport=read(d/'REPORT.json')\nassert read(d/'NATIVE_REPORT.json')['passed'] and formal['model_digest']==report['model']==spec['model_digest']\nassert report['training_steps']==report['optimizer_steps']==0 and len(report['scenes'])==4\ntests=['grasp3_flags','stable_lift4cm10_flags','placement10_flags','placement_end_flags','held1cm_ever_flags','end_held4cm_flags']\ndef intervals(mask,n=1):\n    dx=np.diff(np.r_[False,mask,False].astype(int))\n    return [(int(a+1),int(b)) for a,b in zip(np.flatnonzero(dx==1),np.flatnonzero(dx==-1)) if b-a>=n]\nscored=[];scenes=[]\nfor s in report['scenes']:\n    seed=s['seed'];e=next(v for v in formal['scenes'] if v['seed']==seed)\n    assert sha(d/s['trace'])==s['sha'] and all(sha(d/c['file'])==c['sha'] for c in s['clips'])\n    old,new=e['physical_quality'],s['quality']\n    with np.load(d/s['trace'],allow_pickle=False) as z:\n        h=z['trace'];c=z['fields'].tolist();force=z['contact_N'];terminal=z['done_tick'];home=z['home'];link=z['link_names']\n    assert len(set(link.tolist()))==16 and force.shape==(300,32,3,16) and np.isfinite(force).all() and force.min()>=0\n    assert np.max(abs(home[:,:7]-home[:,8:15]))<.01\n    vf=lambda k:h[:,:,c.index(k)]\n    active=vf('active')>.5\n    free=active&(vf('lower')>.5)&(vf('ab_load')>.05)&(force[:,:,:2].max((2,3))<.01)\n    run=np.zeros_like(free,dtype=int)\n    for t in range(300):run[t]=(1+(run[t-1] if t else 0))*free[t]\n    green=active&(vf('green_grip')>.5)&(vf('table_touch')<.5)\n    strict=green&(run>=11);high=vf('green_bottom')>.04\n    actual=np.max(np.where(green,vf('green_bottom'),0),axis=0)\n    assert np.max(abs(actual-np.array(new['max_held_bottom_clearance_m'])[:,1]))<1e-6\n    original_peak=np.array(old['max_held_bottom_clearance_m'])\n    peakdiff=np.max(abs(np.array(new['max_held_bottom_clearance_m'])-original_peak),1)\n    same=np.ones(32,bool)\n    for k in tests:same&=np.all(np.array(old[k])==np.array(new[k]),axis=1)\n    same&=terminal==np.array(e['original_episode_end_steps'])\n    similar=same&(peakdiff<1e-5)\n    details=dict(seed=seed,exact_flags_and_terminal_lanes=int(same.sum()),flags_terminal_peak_within_001mm_lanes=int(similar.sum()),max_peak_error_m=float(peakdiff.max()))\n    scenes.append(details)\n    for i in range(32):\n        grips=intervals(green[:,i],3)\n        assert bool(grips)==bool(new['grasp3_flags'][i][1])\n        target=i in spec['target_lanes'].get(str(seed),[])\n        if not target and not grips:continue\n        upper=intervals(strict[:,i],3);cert=intervals(free[:,i],10)\n        scored.append(dict(seed=seed,lane=i,formal_target=target,formal_flags_and_terminal_match=bool(same[i]),formal_grip_peaks_match=bool(peakdiff[i]<1e-5),\n            green_clean_intervals=grips,ab_independent_intervals=cert,upper_with_prior_ten_strict_base=upper,\n            ordered_green_bottom_peak_mm=float(np.max(np.where(strict[:,i],vf('green_bottom')[:,i],0))*1000),\n            peak_any_green_when_clean_mm=float(actual[i]*1000),ordered_lift_4cm10=intervals(strict[:,i]&high[:,i],10),\n            clip=next((c['file'] for c in s['clips'] if c['lane']==i),None)))\nsums=dict(episodes=32*len(scenes),same_per_lane_flags_and_terminal=sum(s['exact_flags_and_terminal_lanes'] for s in scenes),\n    same_flags_terminal_and_micrometer_scale_peaks=sum(s['flags_terminal_peak_within_001mm_lanes'] for s in scenes),targets=[r for r in scored if r['formal_target']],\n    any_strict_ordered_green=sum(bool(r['upper_with_prior_ten_strict_base']) for r in scored),any_strict_ordered_lift=sum(bool(r['ordered_lift_4cm10']) for r in scored))\ntarget=next(r for r in scored if r['formal_target'])\nscene=next(v for v in report['scenes'] if v['seed']==target['seed'])\ni=target['lane']\nwith np.load(d/scene['trace'],allow_pickle=False) as z:\n    h=z['trace'][:,i]; cols=z['fields'].tolist()\n    get=lambda name:h[:,cols.index(name)]\n    active=get('active')>.5\n    red=active&(get('red_grip')>.5)&(get('table_touch')<.5)\n    green=active&(get('green_grip')>.5)&(get('table_touch')<.5)\n    red_lift=red&(get('red_bottom')>.04)\n    delta=np.stack([get('tcp_'+axis)-get('green_'+axis) for axis in 'xyz'],axis=-1)\n    target['red_lift_intervals']=intervals(red_lift,10)\n    target['green_lift_intervals_any_time']=intervals(green&(get('green_bottom')>.04),10)\n    target['closest_green_mm']=float(1000*np.linalg.norm(delta,axis=1).min())\n    target['grasp_approaches']=[]\n    for first,last in target['green_clean_intervals']:\n        before=max(0,first-14);stop=first-1\n        target['grasp_approaches'].append(dict(first=first,last=last,\n            tcp_minus_green_mm=np.round(1000*delta[stop],2).tolist(),\n            preceding_commands=np.round(get('jaw_action')[before:stop+1],3).tolist(),\n            actual_jaw_rad=np.round(get('jaw_measured')[before:stop+1],3).tolist() if 'jaw_measured' in cols else [],\n            peak_mm=float(1000*get('green_bottom')[stop:last].max())))\nprint(json.dumps(dict(summary=sums,scenes=scenes)))\n",str(art)],env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1'),
        stdout=subprocess.PIPE,stderr=subprocess.PIPE,universal_newlines=True,timeout=90)
    if p.returncode:raise RuntimeError(p.stderr[-1500:])
    out.update(json.loads(p.stdout))
if out['status'] in ('failed','cancelled'):
    log=art/'native.log'
    if log.is_file():
        with log.open('rb') as stream:
            stream.seek(0,2);stream.seek(max(0,stream.tell()-2200));out['log']=stream.read().decode(errors='replace')
print(json.dumps(out))
