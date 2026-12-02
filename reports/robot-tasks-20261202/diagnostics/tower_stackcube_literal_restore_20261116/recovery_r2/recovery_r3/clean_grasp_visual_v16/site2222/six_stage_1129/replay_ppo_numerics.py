"""Apply the deployed selective bootstrap to the archived PPO rollout with fixed critic values."""
from pathlib import Path
import ast,hashlib,json
import sys
sys.path=[entry for entry in sys.path if Path(entry or '.').resolve()!=Path(__file__).resolve().parent]
import numpy as np
import torch
h=Path(__file__).resolve().parent
out=Path('D:/codex_project/机器人/outputs/Tower_六阶段奖励_20261129/PPO数值修复')
out.mkdir(exist_ok=True)
history=Path('D:/codex_project/机器人/diagnostics/tower_numerics_20261101')
code=(h/'ppo_numerics_audit/tower_ppo_training.py').read_bytes()
fn=next(n for n in ast.parse(code).body if isinstance(n,ast.FunctionDef) and n.name=='_tower_bootstrap')
ns={'torch':torch}
exec(compile(ast.Module(body=[fn],type_ignores=[]),'deployed_bootstrap','exec'),ns)
with np.load(history/'trajectory_v1.npz',allow_pickle=False) as data:
    f,term,trunc,done,ret,v=[data[k] for k in ('final_values','terminations','truncations','dones','returns','values')]
    new=np.zeros_like(f)
    class FrozenReadout:
        def get_value(self,obs,private):return private[:,0]
    for k in range(f.shape[0]):
        for t in range(f.shape[1]):
            ns['_tower_bootstrap'](torch.from_numpy(new[k,t]),torch.from_numpy(done[k,t]),torch.from_numpy(term[k,t]),
                torch.from_numpy(trunc[k,t]),{},torch.from_numpy(f[k,t,:,None]),FrozenReadout(),torch.device('cpu'))
    assert np.all(new[term]==0) and np.array_equal(new[trunc & ~term],f[trunc & ~term])
    delta=np.zeros_like(ret)
    for k in range(len(delta)):
        carry=np.zeros(f.shape[-1])
        for t in reversed(range(f.shape[1])):
            carry=.95*(new[k,t]-f[k,t])+.95*.95*(~done[k,t])*carry
            delta[k,t]=carry
    orig=float(.5*np.mean((ret-v)**2));adjusted=float(.5*np.mean((ret+delta-v)**2))
    archived=json.loads((history/'trajectory_v1_counterfactual.json').read_bytes())['all']
    assert np.isclose(orig,archived['loss_original']) and np.isclose(adjusted,archived['loss_zero_terminal_bootstrap_fixed_values'])
    replay=dict(samples=int(f.size),true_terminations=int(term.sum()),pure_time_limits=int((trunc&~term).sum()),
        max_abs_final_v_on_true_terminals_before=float(np.max(np.abs(f[term]))),max_after=float(np.max(np.abs(new[term]))),
        all_timeout_bootstraps_match=True,old_value_loss=orig,new_value_loss=adjusted,frozen_loss_reduction=1-adjusted/orig)
ready=json.loads((h/'stage_ppo7001.result.json').read_bytes())['data']
assert ready['passed'] and ready['ppo_numerics']['effective_trainer']==hashlib.sha256(code).hexdigest()
doc=dict(job=ready['id'],new_learner_initialization=ready['initial'],native_entry_cpu_test=ready['ppo_numerics'],
         archived_scratch2_r930=replay,control_six_stage_current_gradients=json.loads((h/'all_gradient_rounds22.result.json').read_bytes())['data'],
         vf_coef=.5,actor_lr=.0003,critic_lr=.0003,actor_clip=.5,critic_clip=.5,
         training_partial_reset=False,training_wrapper_ignores_task_terminations=True,
         historical_evidence=str(history/'r82_critic_replay_result.json'),effective_source=str(h/'ppo_numerics_audit/tower_ppo_training.py'))
(out/'PPO修复验证.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2),'utf8')
print(json.dumps(replay))

