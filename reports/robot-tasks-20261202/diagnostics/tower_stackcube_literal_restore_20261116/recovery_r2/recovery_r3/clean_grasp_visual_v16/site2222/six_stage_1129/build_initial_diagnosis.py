from pathlib import Path
import json,ast,base64,zlib,hashlib
d=Path(__file__).resolve().parent
x=json.loads((d/'export_early_actor22.result.json').read_bytes())['data']
raw=x.pop('blob')
assert hashlib.sha256(zlib.decompress(base64.b64decode(raw))).hexdigest()==x['sha']
base='/data4/py/diag_tower_sixstage_early_actor22_20261130'
stage="from pathlib import Path\nimport hashlib,json,base64,zlib\nw=Path("+repr(base)+")\nw.mkdir(exist_ok=True)\nmeta="+repr(x)+"\np=w/'actor.pt'\nb=zlib.decompress(base64.b64decode("+repr(raw)+"))\n"
stage+="""assert hashlib.sha256(b).hexdigest()==meta['sha']
if p.exists():assert hashlib.sha256(p.read_bytes()).hexdigest()==meta['sha']
else:
    with p.open('xb') as f:f.write(b)
s=json.dumps(meta,sort_keys=True);p=w/'official.json'
if p.exists():assert p.read_text()==s
else:
    with p.open('x') as f:f.write(s)
print(json.dumps(meta))
"""
(d/'stage_early_actor2222.py').write_text(stage,'utf8')
s=(d/'queue_smoke.py').read_text('utf8')
s=s.replace('eval_tower_sixstage_reward_readback_2222_20261129_r3','eval_tower_sixstage_first_pick82_2222_20261130_r1')
s=s.replace('IT=2441','IT=82').replace('seeds=fixed[:2]','seeds=fixed[:4]')
i=s.index("cp=weights/(");j=s.index("fixed=training",i)
s=s[:i]+"weights=Path("+repr(base)+")\ncp=weights/'actor.pt'\nev=json.loads((weights/'official.json').read_bytes())\nassert ev['iteration']==IT and ev['episodes']==256 and ev['step']==IT*12288 and sha(cp)==ev['sha']\nev['model_digest']=ev['model']\n"+s[j:]
s=s.replace('Frozen prior policy from HOME with the six-stage reward; physical contact and immediate debit readback.','Frozen first six-stage PPO checkpoint from HOME; measure physical reach, actual opening, alignment and grasp.')
old=next(x.value.value for x in ast.parse(s).body if isinstance(x,ast.Assign) and getattr(x.targets[0],'id','')=='native_code')
n=old.replace('    first_actions=[]','''    metrics=['within_4cm','aligned','aligned_open','red_finger_contact','physical_grasp','eligible_close','carrying','red_open_anywhere','closed_at_red']
    seen=torch.zeros((len(metrics),32),device=u.device,dtype=torch.bool)
    ticks=torch.zeros_like(seen,dtype=torch.long)
    nearest=torch.full((32,),10.,device=u.device)
    near_xy=nearest.clone();near_z=nearest.clone();near_open=nearest.clone()
    alignment_tcp_error=torch.zeros((),device=u.device)
    first_actions=[]''')
k="            charged=active & rg['collision']"
n=n.replace(k,"""            tcp=u.agent.tcp_pos
            alignment_tcp_error=torch.maximum(alignment_tcp_error,(tcp-u.agent.tcp.pose.p).norm(dim=1).max())
            diff=tcp-u.physical_a.pose.p
            xy=diff[:,:2].norm(dim=1);z=diff[:,2];dist=torch.hypot(xy,z-.012)
            openness=reward.ab._compute_gripper_open_reward()
            valid=active & ~was_upper
            closer=valid & (dist<nearest)
            nearest=torch.where(closer,dist,nearest);near_xy=torch.where(closer,xy,near_xy)
            near_z=torch.where(closer,z,near_z);near_open=torch.where(closer,openness,near_open)
            aligned=(xy<=.020)&(z>=-.002)&(z<=.028)
            flags_=torch.stack([dist<=.040,aligned,aligned & (openness>=.70),
                    u._compute_contact_mask(u.gripper_links,u.physical_a),u.agent.is_grasping(u.physical_a),
                    rg['stage']==2,rg['stage']==3,openness>=.7,aligned & (openness<=.40)]) & valid
            seen|=flags_;ticks+=flags_.long()
"""+k)
k="    scene['reward_counts']=counts.tolist()"
n=n.replace(k,"""    scene['first_pick_check']=dict(episode_flags=dict(zip(metrics,seen.tolist())),control_counts=dict(zip(metrics,ticks.sum(1).tolist())),
                nearest=nearest.tolist(),nearest_xy=near_xy.tolist(),nearest_z=near_z.tolist(),opening_at_nearest=near_open.tolist(),
                tcp_position_api_error_m=float(alignment_tcp_error))
"""+k)
compile(n,'native','exec')
s=s.replace('native_code='+repr(old),'native_code='+repr(n))
s=s.replace("if empty and dispatcher.storage_ok() and shutil.disk_usage(W).free>400000000:\n            assert dispatcher.admission(dict(row),1,uuid,int(total),int(free),[])[0]","if empty and dispatcher.storage_ok() and shutil.disk_usage(W).free>400000000 and dispatcher.admission(dict(row),1,uuid,int(total),int(free),[])[0]:")
compile(s,'queue_first_pick','exec')
(d/'queue_first_pick82.py').write_text(s,'utf8')

