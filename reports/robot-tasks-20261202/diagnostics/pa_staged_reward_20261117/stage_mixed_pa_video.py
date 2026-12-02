from pathlib import Path
import shutil,json,hashlib,fcntl,sys,os
base=Path('/home/lpy/claude_exp');old=base/'pa_closed20_video_20261130_r1';w=base/'pa_closed20_mixed_video_20261130_r1'
w.mkdir();(w/'artifacts').mkdir();(w/'tmp').mkdir()
for p in old.glob('*.py'):shutil.copy2(p,w/p.name)
for name in ('source.pt','CONTRACT.json'):shutil.copy2(old/name,w/name)
rt=base/'pa_home_splitclip_20261101';r=w/'runtime';r.mkdir();sub='pick_anything_v11_contact_approach_20261018'
for f in rt.iterdir():
 if f.suffix in ('.py','.json'):shutil.copy2(f,r/f.name)
 elif f.name!=sub and f.name!='__pycache__':(r/f.name).symlink_to(f.resolve(),target_is_directory=f.is_dir())
(r/sub).mkdir()
for f in (rt/sub).iterdir():
 if f.suffix in ('.py','.json'):shutil.copy2(f,r/sub/f.name)
 elif f.name!='__pycache__':(r/sub/f.name).symlink_to(f.resolve(),target_is_directory=f.is_dir())
p=r/sub/'pick_anything.py';s=p.read_text();key='            self.agent.robot.set_qpos(qpos)';assert s.count(key)==1
s=s.replace(key,"""            closed_ids = getattr(self, 'closed_start_lanes', [])
            if closed_ids:
                assert qpos.shape[1] == 13 and len(env_idx) == self.num_envs
                selected = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
                selected[closed_ids] = True
                qpos[selected[env_idx], 7:] = .91
"""+key);p.write_text(s)
p=w/'train.py';s=p.read_text().replace("SOURCE=Path('/home/lpy/claude_exp/pa_home_splitclip_20261101')","SOURCE=ROOT/'runtime'")
s=s.replace("o,i=reset(seed,True,'eval_fixed')","o,i=reset(seed,True,'train')")
s=s.replace(" video=W/'PA_current_train_view_4x4.mp4'",""" initial_q=u.agent.controller.controllers['gripper'].qpos.detach().cpu().tolist()
 assert len(closed_ids)==3
 save('INITIAL_JAWS.json',dict(seed=seed,closed_lanes_zero_based=closed_ids,measured_jaws=initial_q))
 video=W/'PA_current_train_view_4x4.mp4'""")
s=s.replace("draw.text((x+5,y+260),text,fill='white')","""    """.strip()+"""draw.text((x+5,y+260),text,fill='white')
    if lane in closed_ids:
     draw.rectangle((x+1,y+1,x+254,y+254),outline='#ffcb52',width=3)
     draw.rectangle((x+4,y+4,x+132,y+22),fill='#15191f')
     draw.text((x+7,y+6),'CLOSED START',fill='#ffcb52')""")
s=s.replace("if tick==160:canvas.save(W/'preview.png')","if tick==0:canvas.save(W/'preview.png')")
s=s.replace("seed=seed,stats=summarize_attempts(lanes)","seed=seed,closed_lanes=[ix+1 for ix in closed_ids],initial_measured_jaws=initial_q,stats=summarize_attempts(lanes)")
s=s.replace(" env.close()"," sys.stdout.flush();sys.stderr.flush();os._exit(0)")
compile(s,'train.py','exec');p.write_text(s)
shutil.copy2(old/'BUDGET.json',w/'BUDGET.json');b=json.loads((w/'BUDGET.json').read_bytes())
for k in b:
 if k.endswith(('_attempted','_completed')):b[k]=0
(w/'BUDGET.json').write_text(json.dumps(b))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
files=list(w.glob('*.py'))+list(r.glob('*.py'))+list((r/sub).glob('*.py'))+[w/'source.pt',w/'CONTRACT.json',r/'std_camera_dr_v1.json']
pins={str(p.relative_to(w)):sha(p) for p in files};(w/'INPUT_PINS.json').write_text(json.dumps(pins));pins['INPUT_PINS.json']=sha(w/'INPUT_PINS.json')
q=Path('/home/lpy/claude_exp_queue_20261027/claude_queue');sys.path.insert(0,str(q));import unified_dispatcher as d
with (q/'queue.lock').open('a') as f:
 fcntl.flock(f,fcntl.LOCK_EX);rows=list(map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()));prev=next(x for x in rows if x['id']==old.name)
 keys=('host','priority','priority_tier_requested','measured_peak_mib','peak_mib','kind')
 j={k:prev[k] for k in keys}
 j.update(id=w.name,status='queued',dependencies=[],preferred_gpu=1,command=[prev['command'][0],'-Bu',str(w/'train.py')],workdir=str(w),artifact_path=str(w),log=str(w/'run.log'),supervisor_log=str(w/'guard.log'),max_runtime_seconds=1800,guard_retry=False,automatic_retry=False,no_automatic_retry=True,resume_checkpoint=str(w/'NO_REPLAY'),env=dict(prev['env'],TMPDIR=str(w/'tmp'),PA_CANONICAL_JOB_ID=w.name),transfer_manifest=pins,authorization=dict(authorized=True,reason='User requested mixed closed initial states in video'))
 assert d.verified(j) and all(x['id']!=w.name for x in rows);rows.append(j);d.save_queue(rows)
print(w.name)

