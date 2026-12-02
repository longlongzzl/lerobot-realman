"""Compare actual contacts only after a common natural green lift verified against the fixed replay."""
import json,os,subprocess
from pathlib import Path
b=Path('/data4/py')
w=b/'eval_tower_height_contact_1394_2222_20261127'
art=w/'artifacts'
r=next((r for line in (b/'claude_queue/queue.jsonl').read_bytes().splitlines() if (r:=json.loads(line))['id']==w.name),{})
out=dict(status=r.get('status'),gpu=r.get('gpu'),reason=r.get('reason'),rc=r.get('exit_code'))
if (art/'REPORT.json').exists():out['completed_seeds']=len(json.loads((art/'REPORT.json').read_bytes())['scenes'])
code="""
import hashlib,json,sys
from pathlib import Path
import numpy as np
a,baseline=map(Path,sys.argv[1:])
rep=json.loads((a/'REPORT.json').read_bytes());ref=json.loads((baseline/'REPORT.json').read_bytes())
assert rep['model']==ref['model'] and rep['training_steps']==rep['optimizer_steps']==0
receipt=json.loads((a/'EVALUATION_RECEIPT.json').read_bytes())
assert receipt['passed'] and receipt['episodes']==512 and len(rep['scenes'])==16
def read(root,scene,key,sha):
    f=root/scene[key];assert hashlib.sha256(f.read_bytes()).hexdigest()==scene[sha]
    with np.load(f,allow_pickle=False) as z:return dict(zip(z['fields'].tolist(),np.moveaxis(z['values'],-1,0)))
def score(h,i,begin,end,full20):
    v={k:x[begin:end,i] for k,x in h.items()};held=(v['active']>.5)&(v['green_grip']>.5)
    support=v['supported']>.5
    contact=held&(v['base_pose']>.5)&(v['green_red_N']>.05)&(v['xy']>.020)&(v['z']<0)
    hold=held&support
    ix=np.flatnonzero(~hold);stop=int(ix[0]) if len(ix) else len(held)
    assert hold[0]
    shift=np.hypot(v['red_x']-v['red_x'][0],v['red_y']-v['red_y'][0])
    far=hold&(v['xy']>.02)
    return dict(low_side=bool(contact.any()),first_streak_side_on_loss=bool(stop<len(held) and not support[stop] and contact[max(0,stop-3):stop+4].any()),
        held_steps=stop,far_up=bool((far&(v['z']>=0)).any()),far_hover12=bool((far&(v['z']>=.012)).any()),
        best_xy_mm=float(1000*v['xy'][hold].min()),xy20=bool((hold&(v['xy']<=.020)).any()),
        top_pose=bool((hold&(v['top_pose']>.5)).any()),max_red_shift_while_held_mm=float(1000*shift[held].max()),
        max_red_shift_episode_mm=float(1000*shift[v['active']>.5].max()),full=bool(full20 and ((v['active']>.5)&(v['success']>.5)).any()),
        change_requests=int((v['vertical_target_add']>0).sum()),max_command_xy_error_mm=float(1000*v['horizontal_target_error'].max()))
rows=[];absent=[];official_lifts=0;home=0
for sc in ref['scenes']:
    seed=sc['seed']
    v0,v1=[next(q for q in rep['scenes'] if q['seed']==seed and q['assist']==tag) for tag in (False,True)]
    h0,h1=read(a,v0,'trace','sha'),read(a,v1,'trace','sha')
    f=read(baseline,sc,'upper_trace','upper_trace_sha')
    f1=read(baseline,sc,'contact_ledger','contact_ledger_sha')
    home+=sum(x==y==z for x,y,z in zip(v0['initial_rgb'],v1['initial_rgb'],sc['first_rgb_sha256']))
    for i in range(32):
        times=[sc['first_ticks'][k][i] for k in ['red_grasp3','red_lift10','carried_lower10','carried_green_grasp3','carried_green_lift10']]
        if not all(times) or times!=sorted(times):continue
        official_lifts+=1
        orig=v0['records'].get(str(i));alt=v1['records'].get(str(i))
        end=sc['original_episode_end_steps'][i];t=times[-1]-1
        keys=[('supported','supported'),('green_grip','grip'),('xy','xy'),('z','z'),('top_load','top_load'),('base_pose','base_pose')]
        error=max(np.abs(h0[k][:end,i]-f[k2][:end,i]).max() for k,k2 in keys)
        force_error=np.abs(h0['green_red_N'][:end,i]-f1['green_red_N'][:end,i]).max()
        home_matches=v0['initial_rgb'][i]==v1['initial_rgb'][i]==sc['first_rgb_sha256'][i]
        if not orig or not alt or not home_matches or error>3e-5 or force_error>3e-4:
            absent.append(dict(seed=seed,lane=i,home=home_matches,geom=float(error),force=float(force_error)));continue
        j=orig['t']-1
        common=orig['t']==alt['t'] and orig['rgb']==alt['rgb'] and all(np.allclose(orig[k],alt[k],atol=3e-5,rtol=1e-5) for k in ('state','poses','original_action'))
        assert common and all(np.allclose(h0[k][:j,i],h1[k][:j,i],atol=3e-5,rtol=1e-5) for k in h0) and j>t
        assert v0['first'][i][3]==v1['first'][i][3]==times[-1]
        row=dict(seed=seed,lane=i,lift=times[-1],first_correction=orig['t'],native=score(h0,i,t,end,v0['first'][i][4]),assisted=score(h1,i,t,300,v1['first'][i][4]))
        row['reward_windows']={}
        for count in (1,4,8,16,32):
            stop=j+count
            if stop>end or stop>300:continue
            live=all((h['active'][j:stop,i]>.5).all() for h in (h0,h1))
            held=all(((h['green_grip'][j:stop,i]>.5)&(h['supported'][j:stop,i]>.5)).all() for h in (h0,h1))
            if live:
                gain=.95**np.arange(count)@(h1['reward'][j:stop,i]-h0['reward'][j:stop,i])
                row['reward_windows'][count]=dict(both_still_held=bool(held),assisted_minus_native=float(gain),
                    z_difference_mm=float(1000*(h1['z'][stop-1,i]-h0['z'][stop-1,i])),
                    xy_difference_mm=float(1000*(h1['xy'][stop-1,i]-h0['xy'][stop-1,i])))
        low=(h0['active'][:,i]>.5)&(h0['green_grip'][:,i]>.5)&(h0['base_pose'][:,i]>.5)&(h0['green_red_N'][:,i]>.05)&(h0['xy'][:,i]>.020)&(h0['z'][:,i]<0)
        at=np.flatnonzero(low[t:end])
        if len(at):
            x=t+int(at[0])
            row['at_native_first_side']=dict(t=x+1,assisted_still_carrying=bool(h1['active'][x,i]>.5 and h1['green_grip'][x,i]>.5),
                assisted_base_supported=bool(h1['supported'][x,i]>.5),native_xy_mm=float(1000*h0['xy'][x,i]),
                assisted_xy_mm=float(1000*h1['xy'][x,i]),native_z_mm=float(1000*h0['z'][x,i]),assisted_z_mm=float(1000*h1['z'][x,i]))
        rows.append(row)
stats={}
for label in ('native','assisted'):
    stats[label]={k:sum(row[label][k] for row in rows) for k in ('low_side','first_streak_side_on_loss','far_up','far_hover12','xy20','top_pose','full')}
print(json.dumps(dict(official_lifts=official_lifts,matched=len(rows),unmatched=absent,matched_initial_rgb_across_256=home,models=rep['model'],summary=stats,rows=rows)))
"""
if out['status']=='completed':
    prev=b/'eval_tower_green_postlift_1394_fixed_2222_20261126/artifacts'
    p=subprocess.run(['/data4/py/baseline_validation_22/venv/bin/python','-B','-c',code,str(art),str(prev)],capture_output=True,text=True,
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'},timeout=70)
    if p.returncode:raise RuntimeError(p.stderr[-1300:])
    out.update(json.loads(p.stdout))
elif out['status'] in ('failed','cancelled','stopped'):
    f=art/'native.log'
    if f.is_file():
        with f.open('rb') as stream:stream.seek(0,2);stream.seek(max(0,stream.tell()-2100));out['tail']=stream.read().decode(errors='replace')
print(json.dumps(out))
