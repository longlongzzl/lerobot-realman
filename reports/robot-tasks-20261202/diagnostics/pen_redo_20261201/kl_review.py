"""Same-observation distribution drift from the saved first PPO step."""
from pathlib import Path
import io,base64,json,subprocess
import numpy as np
d=Path(__file__).resolve().parent
with np.load(d/'audit/ppo.npz') as a, np.load(d/'pen_redo_grasp_20261201_r2/eval_8194304_26120111.npz') as source:
    q=a['initial_q'][:,:8]; state=source['original_initial_state']
    assert np.allclose(state[:,8:15],source['original_initial_q'][:,:7])
    rest=state[:,8:15]-state[:,15:22]
    assert np.max(np.ptp(rest,axis=0))<.000002
    s=np.concatenate((q,q[:,:7],q[:,:7]-rest[0]),axis=1)
    buf=io.BytesIO()
    np.savez_compressed(buf,rgb=a['initial_rgb'],state=s,boxes=a['boxes'][0],native=a['policy'][0])
pre=(d.parent/'pen_xy_research12h_20261122/cpu_forward.py').read_text().split('@torch.no_grad()')[0]
x=pre.index('ROOT=');y=pre.index('source=',x)
pre=pre[:x]+"ROOT=Path('/data4/py/pen_redo_grasp_20261201_r2')\n"+pre[y:]
script="""
from collections import defaultdict
sys.path.insert(0,str(ROOT))
import neutral
data=np.load(io.BytesIO(base64.b64decode(DATA)))
cfg=json.loads((ROOT/'artifacts/CONFIG.json').read_text())
c=torch.load('/data4/py/pen_oracle_ppo_20261129_r1/artifacts/latest.pt',map_location='cpu',weights_only=False)
roi=['gripper','object','holder']
sample=dict(state=torch.zeros(1,22),rgb_0=torch.zeros(1,128,128,3,dtype=torch.uint8))
env=types.SimpleNamespace(unwrapped=types.SimpleNamespace(single_action_space=types.SimpleNamespace(shape=(8,))))
agent=Agent(cfg['method'],cfg['sigma'],env,sample,net_type=cfg['net_type'],choice=cfg['choice'],tcl_choice=cfg['tcl_choice'],device='cpu',z_detach=cfg['z_detach'],private_dim=c['model']['state_proj.0.weight'].shape[1],search_entropy=cfg['search_entropy'],act_type=cfg['act_type'],critic_use_pi=cfg['critic_use_pi'],roi_keys=tuple(roi))
agent.load_state_dict(c['model'],strict=True)
agent.eval()
obs={'state':torch.from_numpy(data['state']), 'rgb_0':torch.from_numpy(data['rgb'])}
for i,r in enumerate(roi):obs['roi_bbox_0_'+r]=torch.from_numpy(data['boxes'][:,i])
with torch.no_grad():
    err=(agent.get_action(obs,None,True)-torch.from_numpy(data['native'])).abs().max()
    assert err<.0002,err
    opt=torch.optim.Adam(agent.parameters(),lr=.00005,eps=1e-5)
    opt.load_state_dict(c['optimizer'])
    neutral.initialize(agent,opt)
    m=agent.get_action(obs,None,True)
    s=agent.actor_logstd.exp().clone()
    snapshot={key:t.clone() for key,t in agent.state_dict().items()}
    post=torch.load('/data4/py/pen_diag_logs_20261201/neutral_iter1002.pt',map_location='cpu',weights_only=False)
    assert post['updates']==c['updates']+1
    agent.load_state_dict(post['model'],strict=True)
    n=agent.get_action(obs,None,True)
    v=agent.actor_logstd.exp()
    kl=v.log()-s.log()+(s.square()+(m-n).square())/(2*v.square())-.5
    scales={}
    params=set(dict(agent.named_parameters()))
    for scale in (0.5,0.2,0.05,0.02):
        blend={k:(torch.lerp(t,post['model'][k],scale) if k in params else post['model'][k]) for k,t in snapshot.items()}
        agent.load_state_dict(blend,strict=True)
        mean=agent.get_action(obs,None,True)
        stdev=agent.actor_logstd.exp()
        score=stdev.log()-s.log()+(s.square()+(m-mean).square())/(2*stdev.square())-.5
        scales[str(scale)]=float(score.sum(1).mean())
    print(json.dumps(dict(n=16,observation='fixed ordinary reset',native_raw_mean_readback_max_abs=float(err),actual_updates=1,kl_arm=float(kl[:,:7].sum(1).mean()),kl_jaw=float(kl[:,7].mean()),closure_mean_delta_pp=float(50*(n-m)[:,7].mean()),std_raw=[float(s[0,7]),float(v[0,7])],one_step_parameter_interpolation_KL=scales)))
"""
ssh=['D:/Program Files/Git/usr/bin/ssh.exe','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-p','2222','py@166.111.86.36']
src=pre+'\nimport base64,io\nDATA='+repr(base64.b64encode(buf.getvalue()).decode())+'\n'+script
res=subprocess.run(ssh+['OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /data4/py/baseline_validation_22/venv/bin/python -B -'],input=src.encode(),capture_output=True)
if res.returncode:raise RuntimeError(res.stderr.decode()[-1500:])
val=json.loads(res.stdout.decode().strip().splitlines()[-1])
(d/'first_update_KL.json').write_text(json.dumps(val,indent=2))
print(val)
