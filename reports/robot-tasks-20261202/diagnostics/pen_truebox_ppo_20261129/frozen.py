from paired import Observer as Aligned,reset_replay
import json,hashlib,os
from pathlib import Path
import torch,numpy as np

class Observer(Aligned):
 @torch.no_grad()
 def start(self,agent,opt,envs,vec):
    cfg=json.loads((self.work/'ADMISSION.json').read_text())
    p=Path(cfg['transfer_model'])
    assert not opt.state and hashlib.sha256(p.read_bytes()).hexdigest()==cfg['transfer_hash']
    agent.load_state_dict(torch.load(p,map_location='cpu',weights_only=True),strict=True)
    with np.load(cfg['recording']) as f:
        self.actions=torch.as_tensor(f['original_mean'],device=vec.unwrapped.device)
        self.initial_rgb=f['original_initial_rgb'][:2].copy()
    self.starts=(161,177);self.eval_vector=vec
    self.evaluate_node(0,agent)
    obs,info=reset_replay(vec)
    u=vec.unwrapped
    peak=torch.zeros(16,device=u.device);grasp=peak.bool();clean=grasp.clone();run=peak.clone();stable=grasp.clone()
    displacement=peak.clone();start=u.pen.pose.p.clone()
    for t in range(299):
        act=agent.get_action(obs,None,True)
        obs,_,done,trunc,info=vec.step(act)
        assert not done.any() and not trunc.any()
        held=info['is_grasped'];quality=info['fit_acquisition_clean']
        peak=torch.maximum(peak,info['gripper_closed_fraction']);grasp|=held;clean|=held&quality
        run=torch.where(held&quality,run+1,torch.zeros_like(run));stable|=run>=10
        displacement=torch.maximum(displacement,(u.pen.pose.p[:,:2]-start[:,:2]).norm(dim=1)*1000)
    self.write('COMPLETED.json',dict(ordinary_ever=grasp.tolist(),ordinary_clean=clean.tolist(),ordinary_stable_clean=stable.tolist(),ordinary_endheld=held.tolist(),peak=peak.tolist(),max_displacement_mm=displacement.tolist(),optimizer_steps=0))
    os._exit(0)
