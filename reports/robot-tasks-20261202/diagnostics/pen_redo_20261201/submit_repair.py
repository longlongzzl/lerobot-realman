from pathlib import Path
import base64
import json
import subprocess
import sys
import numpy as np

d=Path(__file__).resolve().parent
revision=sys.argv[1]
assert revision in ['r1','r2','r3','r4']
root=d.parent
source=root/'pen_xy_research12h_20261122/softseed_237022.npz'
bank=d/'tmp/curriculum_source.npz'
with np.load(source) as data:
    np.savez_compressed(bank, **{k:data['237022_'+k] for k in ['action','tcp','initial_rgb']})
s=(root/'pen_aligned_reward_20261127/stage.template').read_text()
s=s.replace("P=base/'pen_segment_continue_4m_20261125_r1'", "P=base/'pen_oracle_ppo_20261129_r1'").replace("W=base/'pen_aligned_reward_20261127_r1'","W=base/'pen_redo_grasp_20261201_"+revision+"'")
a=s.index("ck=P/");b=s.index("assert all(sha",a)
s=s[:a]+"""ck=P/'artifacts/latest.pt'
h='3395b2b0425410efde42111adf68b9d3fbf318cf4ce52b92a2e59483242fe223'
assert sha(ck)==h and json.loads((P/'artifacts/COMPLETED.json').read_text())['steps']==8194304
"""+s[b:]
a=s.index("p=W/'train.py'");b=s.index('# Compile',a)
edits="""p=W/'train.py'
v=replace(p.read_text(),'from paired import Observer','from curriculum import Observer')
v=v.replace('131072','65536')
p.write_text(v)
p=W/'ab_eval.py'
v=replace(p.read_text(),'[223011,223022]',"([26120111,26120122] if step==self.cfg['total_steps'] else [26120111])")
v=replace(v,"modes=['original','shift_x' if num%2==0 else 'shift_y']","modes=['original']")
p.write_text(v)
p=W/'ab_observer.py'
p.write_text(replace(p.read_text(),'(8063232,124588,985)','(8194304,126636,1001)').replace('counts=[32,32]',"counts=self.cfg['counts']"))
record=W/'curriculum_source.npz'
"""
files={'curriculum.py':(d/'curriculum.py').read_bytes(),'curriculum_source.npz':bank.read_bytes()}
if revision in ('r2','r3'):
    cur=files['curriculum.py'].decode()
    x=cur.index('        bias = agent.actor_mean');y=cur.index('        cls = type(env)',x)
    cur=cur[:x]+"""        initialization=__import__('neutral').initialize(agent,opt)
        self.write('INIT.json',dict(examples=examples,counts=[16,16,16,16],initialization=initialization))
"""+cur[y:]
    cur=cur.replace('            rows = torch.as_tensor', '            selected=torch.sort(selected).values\n            rows = torch.as_tensor')
    cur=cur.replace('                    assert torch.equal(values,actual[g][n][natural])','                    assert torch.equal(values,actual[g][n][natural])\n                    assert (actual[g][n][selected]-state_bank[g][n][rows]).abs().max()<2e-5')
    cur=cur.replace('        self.stages = torch.zeros',"""        cmd=agent.get_action(obs,None,True)[:,-1].clamp(-1,1)
        c=info['gripper_closed_fraction'].clamp(0,1)
        q=self.train.agent.robot.get_qpos()
        assert torch.allclose(obs['state'][:,7],q[:,7],atol=2e-5)
        err=(.5*(1+cmd)-c).abs()
        assert float(err.max())<.003,(obs['state'][:,7],q[:,7],err)
        self.write('NEUTRAL.json',dict(max_error_in_closure_fraction=float(err.max()),start_closure=c.tolist()))
        self.stages = torch.zeros""")
    if revision=='r3':
        cur=cur.replace("        initialization=__import__('neutral').initialize(agent,opt)", "        initialization=__import__('neutral').initialize(agent,opt)\n        assert len(opt.param_groups)==1\n        opt.param_groups[0]['lr']=1.e-6")
        cur=cur.replace('steps = (60, 119, 174)','steps = (60, 119, 174, 183)')
        cur=cur.replace('        def initialize(u, ids, options):','        resets=0\n        def initialize(u, ids, options):\n            nonlocal resets')
        cur=cur.replace('            initial = u.scene.get_sim_state()',"""            # The first 300 controls use the same initial state distribution
            # as the original-step-size branch. On later full resets the last
            # 16 lanes start at a further contact-free point in that approach.
            if resets:
                rows[-16:]+=16
            resets+=1
            initial = u.scene.get_sim_state()""")
        cur=cur.replace('1+group//16','1+(group//16).clamp_max(2)')
    files['curriculum.py']=cur.encode()
    files['neutral.py']=(d/'neutral.py').read_bytes()
    rewardcode=(d/'reward_check_submit.py').read_text().split('edits="""',1)[1].split('"""',1)[0]
    # Recover the literal text used to patch only first-pinch measurement.
    import ast
    rewardcode=ast.literal_eval('"""'+rewardcode+'"""')
    edits+=rewardcode.replace('s=rep(','s=replace(')
    files['acquisition_reward.py']=(d/'acquisition_reward.py').read_bytes()
for name,content in files.items():
    edits+="(W/"+repr(name)+").write_bytes(base64.b64decode("+repr(base64.b64encode(content).decode())+"))\n"
if revision=='r3':
    edits+="""p=W/'train.py'
v=p.read_text().replace('learning_rate=5e-5','learning_rate=1e-6')
p.write_text(v)
p=W/'paper_bound.py'
v=p.read_text()
v=replace(v,'        return action, probs.log_prob(action).sum(1), probs.entropy().sum(1), value, tcl, plot_info', '        self.audit_mean=action_mean.detach()\\n        self.audit_std=action_std.detach()\\n        return action, probs.log_prob(action).sum(1), probs.entropy().sum(1), value, tcl, plot_info')
v=replace(v,'    logprobs = torch.zeros((args.num_steps, args.num_envs)).to(device)','    logprobs = torch.zeros((args.num_steps, args.num_envs)).to(device)\\n    audit_means=torch.zeros(args.num_steps,args.num_envs,8,device=device)\\n    audit_stds=torch.empty_like(audit_means)')
v=replace(v,'            logprobs[step] = logprob','            logprobs[step] = logprob\\n            audit_means[step]=agent.audit_mean\\n            audit_stds[step]=agent.audit_std')
v=replace(v,'                if train_step_num==monitor.base_updates: monitor.check_kl(approx_kl)', '''                if start==0 or float(approx_kl)>args.target_kl:
                    with torch.no_grad():
                        old_mu=audit_means.reshape(-1,8)[mb_inds]
                        old_sd=audit_stds.reshape(-1,8)[mb_inds]
                        mu,sd=agent.audit_mean,agent.audit_std
                        kl=(sd.log()-old_sd.log()+(old_sd.square()+(old_mu-mu).square())/(2*sd.square())-.5).mean(0)
                        with (monitor.dir/'kl_by_action.jsonl').open('a') as sink:
                            print(__import__('json').dumps(dict(iteration=iteration,updates=train_step_num,threshold=args.target_kl,sampled=float(approx_kl),analytic=kl.tolist(),std=sd[0].tolist())),file=sink)
                if train_step_num==monitor.base_updates: monitor.check_kl(approx_kl)''')
p.write_text(v)
"""
s=s[:a]+edits+s[b:]
s=s.replace('counts=[16,32,16]','counts=[16,16,16,16]').replace('recording=str(record)',"condition='oracle_mixed_reset_jaw_exploration',recording=str(record)")
s=s.replace('parent_steps=8063232,training_steps_cap=0,total_steps=0,eval_steps=[]','parent_steps=8194304,training_steps_cap=65536,total_steps=8259840,eval_steps=[8259840]')
s=s.replace('training_steps_cap=0,evaluation_steps_cap=23920,optimizer_updates_cap=0','training_steps_cap=65536,evaluation_steps_cap=18000,optimizer_updates_cap=1024')
s=s.replace('new_training_steps=0,evaluation_steps_cap=23920','new_training_steps=65536,evaluation_steps_cap=18000')
s=s.replace('m.mem()>=.4','m.mem()>=.2 and m.storage_ok()')
compile(s,'submit','exec')
ssh=['D:/Program Files/Git/usr/bin/ssh.exe','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-p','2222','py@166.111.86.36']
subprocess.run(ssh+['/usr/bin/python3 -'],input=s.encode(),check=True)
