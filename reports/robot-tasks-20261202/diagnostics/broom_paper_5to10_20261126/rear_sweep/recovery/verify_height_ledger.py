"""Exercise the actual V60 ledger reconstruction across charged control steps."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from mani_skill.utils.structs.pose import Pose
from RM75_sweep_table_v60 import BoundedSuccessReward


class ReusedTerms:
    num_envs=2
    device='cpu'
    def __init__(self):
        self.elapsed_steps=torch.zeros(2,dtype=torch.long)
        self.layout={'desk_top_z':.1}
        self.broom=SimpleNamespace()
        z=torch.zeros(2); f=z.bool()
        self.shared=dict(reward=z,positive_total=z,reaim_shaping=z,paper=z,failure_cost=z,
                         direct_touch_cost=z,obstacle_cost=z,clean_held=~f,safe=~f,qualified_success=f,
                         qualified_brushed=f,qualified_crossed=f,failed=f)
    def _initialize_episode(self,idx,options):
        self.elapsed_steps[idx]=0
    def compute_dense_reward(self,obs,action,info):
        self.reward_terms=self.shared
        return self.shared['reward']


def run(install):
    class TestEnv(BoundedSuccessReward,ReusedTerms):
        pass
    install(TestEnv)
    env=TestEnv()
    env._initialize_episode(torch.arange(2),{})
    info=dict(paper_center_progress=torch.zeros(2))
    def step(height):
        pose=torch.tensor([[0.,0.,.1+height,1.,0.,0.,0.],[0.,0.,.15,1.,0.,0.,0.]])
        env.broom.pose=Pose.create(pose)
        env.elapsed_steps+=1
        result=env.compute_dense_reward(None,None,info)
        assert torch.equal(result,env.compute_dense_reward(None,None,info))
        return result
    target=.24235820770263672
    r=step(.20+target*.25/55.)
    assert abs(r[0].item()+target)<1.e-4 and r[1]==0
    assert torch.equal(step(.09),torch.zeros(2))
    assert 'brush_peak_cost' not in env.shared
    env._initialize_episode(torch.tensor([0]),{})
    assert torch.allclose(step(.45),torch.tensor([-55.,0.]),atol=1.e-4)


if __name__=='__main__':
    import importlib.util
    spec=importlib.util.spec_from_file_location('archived_height',Path(sys.argv[1])/'brush_height_reward.py')
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    try:
        run(old.install)
    except AssertionError as e:
        assert e.args and abs(float(e.args[0])-.24235820770263672)<1e-4
        reproduced=float(e.args[0])
    else:
        raise AssertionError('Archived failure was not reproduced')
    from brush_height_reward import install
    run(install)
    print(json.dumps(dict(archived_rebuild_error=reproduced,fixed_passed=True)))
