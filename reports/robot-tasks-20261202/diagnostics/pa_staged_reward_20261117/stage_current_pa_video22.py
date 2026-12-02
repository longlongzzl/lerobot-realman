from pathlib import Path
import json,tarfile,hashlib,shutil,sys,fcntl,time
root=Path('/home/lpy/claude_exp');w=root/'pa_closed20_video_20261130_r1';w.mkdir();(w/'artifacts').mkdir();(w/'tmp').mkdir()
pkg=root/'pa_current_video_inputs_20261130.tar';assert hashlib.sha256(pkg.read_bytes()).hexdigest()=='b83a146374e2d0290d55f12f1bf83c39fdaefb6c15bfac446b633a803c025fc1'
with tarfile.open(pkg) as t:
 assert all('/' not in x.name for x in t.getmembers());t.extractall(w)
s=(w/'train.py').read_text().replace("SOURCE=ROOT/'runtime'","SOURCE=Path('/home/lpy/claude_exp/pa_home_splitclip_20261101')")
s=s[:s.index(' best=(-1,-1,-1,-1)')]+""" checkpoint_data=real_torch_load(ROOT/'source.pt',map_location='cpu',weights_only=False)
 agent.load_state_dict(checkpoint_data['model'])
 digest=model_digest(agent.state_dict())
 assert digest==checkpoint_data['model_digest']
 iteration=checkpoint_data['iteration'];training_steps=checkpoint_data['training_completed']
 del checkpoint_data
 import imageio.v2 as imageio
 from PIL import Image,ImageDraw
 seed=300104
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 agent.eval();o,i=reset(seed,True,'eval_fixed')
 video=W/'PA_current_train_view_4x4.mp4'
 writer=imageio.get_writer(str(video),fps=20,codec='libx264',quality=8,macro_block_size=1,ffmpeg_params=['-pix_fmt','yuv420p','-movflags','+faststart'])
 try:
  for tick in range(321):
   pixels=o['rgb_0'].detach().cpu().numpy()
   assert pixels.shape==(16,128,128,3) and pixels.dtype==np.uint8
   canvas=Image.new('RGB',(1024,1152),'#15191f');draw=ImageDraw.Draw(canvas)
   draw.text((12,10),'PickAnything | %d steps | Policy RGB | seed %d | %.2fs'%(training_steps,seed,tick/20),fill='white')
   for lane in range(16):
    x=(lane%4)*256;y=32+(lane//4)*280
    canvas.paste(Image.fromarray(pixels[lane]).resize((256,256),Image.Resampling.NEAREST),(x,y))
    text='%02d %s | grasp %d lift %d'%(lane+1,str(u.visdex_model_ids[lane]),int(i['grasp_ever'][lane]),int(i['lift_ever'][lane]))
    draw.text((x+5,y+260),text,fill='white')
   writer.append_data(np.asarray(canvas))
   if tick==160:canvas.save(W/'preview.png')
   if tick<320:o,_,_,_,i=step(sample(o,i,True)[0],'evaluation')
 finally:writer.close()
 lanes,_=classify_rollout(attempt_observation_frames);budget.flush()
 assert model_digest(agent.state_dict())==digest
 assert budget.read()['training_completed']==budget.read()['optimizer_completed']==0
 save('VIDEO.json',dict(iteration=iteration,training_steps=training_steps,seed=seed,stats=summarize_attempts(lanes),frames=321,fps=20,source='actor observation rgb_0',shape=[16,128,128,3],model_digest=digest,sha256=sha(video),bytes=video.stat().st_size,budget=budget.read()))
 env.close()
if __name__=='__main__':
 try:main()
 except BaseException:
  save('FAILURE.json',dict(traceback=traceback.format_exc()));raise
"""
compile(s,'train.py','exec');(w/'train.py').write_text(s)
c=json.loads((w/'CONTRACT.json').read_bytes());c['wall_seconds']=1800;(w/'CONTRACT.json').write_text(json.dumps(c))
b={k+'_'+v:0 for k in ['training','evaluation','physical','main','critic','roi','optimizer'] for v in ['attempted','completed']}
b.update(training_cap=0,evaluation_cap=5120,physical_cap=5120,optimizer_cap=0);(w/'BUDGET.json').write_text(json.dumps(b))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
pins={p.name:sha(p) for p in list(w.glob('*.py'))+[w/'CONTRACT.json',w/'source.pt']};(w/'INPUT_PINS.json').write_text(json.dumps(pins));pins['INPUT_PINS.json']=sha(w/'INPUT_PINS.json')
q=Path('/home/lpy/claude_exp_queue_20261027/claude_queue');sys.path.insert(0,str(q));import unified_dispatcher as d
with (q/'queue.lock').open('a') as f:
 fcntl.flock(f,fcntl.LOCK_EX);rows=list(map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()))
 prev=next(x for x in rows if x['id']=='pa_cp3062_policy_rgb_22_20261126_r1')
 keys=('host','priority','priority_tier_requested','measured_peak_mib','peak_mib','kind')
 j={k:prev[k] for k in keys}
 j.update(id=w.name,status='queued',dependencies=[],preferred_gpu=1,command=[prev['command'][0],'-Bu',str(w/'train.py')],workdir=str(w),artifact_path=str(w),log=str(w/'run.log'),supervisor_log=str(w/'guard.log'),max_runtime_seconds=1800,guard_retry=False,automatic_retry=False,no_automatic_retry=True,resume_checkpoint=str(w/'NO_REPLAY'),env=dict(prev['env'],TMPDIR=str(w/'tmp'),PA_CANONICAL_JOB_ID=w.name),transfer_manifest=pins,authorization=dict(authorized=True,reason='user requested 4x4 current policy video'))
 assert d.verified(j) and all(x['id']!=w.name for x in rows)
 rows.append(j);d.save_queue(rows)
print(json.dumps(dict(id=w.name,registered=True)))

