import ast
from pathlib import Path
here=Path(__file__).parent.resolve()
base=here.parent/'upper_trace_candidate/role_policy_candidate/lifted_green_transport'
s=(base/'queue_carry_eval_2441_fixed.py').read_text('utf8')
def once(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
s=s.replace('eval_tower_green_postlift_2441_fixed_2222_20261126','eval_tower_sixstage_reward_readback_2222_20261129_r3')
s=once(s,"D=BASE/'codex_tower_green_postlift_stack_s1_2222_20261126_r1'","D=BASE/'codex_tower_six_stage_contact_s1_2222_20261129_r3'\nweights=BASE/'codex_tower_green_postlift_red_topple_s1_2222_20261127_r1'")
s=s.replace("cp=D/(","cp=weights/(").replace("official=D/(","official=weights/(")
s=s.replace('diag_tower_green_postlift_checkpoints_2222_20261126','diag_tower_red_topple_checkpoints_2222_20261127')
s=s.replace("'tower_green_postlift_stack_v1'","'tower_green_postlift_red_topple_v1'")
s=once(s,"seeds=fixed if group=='fixed' else unseen","seeds=fixed[:2]")
s=s.replace('Tower-released-roles-green-postlift-stack-v1','Tower-six-stage-contact-v1')
s=s.replace("D/'artifacts/native/NATIVE_REWARD_GATE.json'","D/'CPU_RECIPE_ACCEPTANCE.json'")
s=once(s,"method='Deterministic frozen post-lift reward PPO from HOME, '+group+' scenes, ordered lower-to-upper physical scoring'","method='Frozen prior policy from HOME with the six-stage reward; physical contact and immediate debit readback.'") if "method='Deterministic frozen post-lift reward PPO from HOME, '+group+' scenes, ordered lower-to-upper physical scoring'" in s else s
n=next(x.value.value for x in ast.parse(s).body if isinstance(x,ast.Assign) and getattr(x.targets[0],'id','')=='native_code')
m=once(n,"    upper_trace=[]","""    upper_trace=[]
    from native_reference_gate import validate
    gate=validate(u)
    assert gate['six_stage_reward_active'] and gate['reward_max_abs_error']==0
    counts=torch.zeros(15,device=u.device,dtype=torch.long)
    green_touched=torch.zeros_like(active)""")
m=once(m,"            obs,_,term,trunc,info=env.step(action)","""            was_upper=obs['state'][:,22]>.5
            obs,paid,term,trunc,info=env.step(action)
            reward=u._stack_pairs
            rg=reward.last_pair_rewards
            assert torch.allclose(paid,reward.paid/8,atol=1e-6,rtol=0)
            wrong_touch=u._compute_contact_mask(u.gripper_links,u.physical_b) | torch.where(was_upper,
                u._compute_contact_mask(u.gripper_links,u.physical_a),u._compute_contact_mask(u.gripper_links,u.cube_c))
            assert torch.equal(wrong_touch[active],rg['wrong_gripper'][active])
            charged=active & rg['collision']
            assert (paid[charged]<=-.25+1e-6).all()
            pre=active & was_upper & ~green_touched & ~u.agent.is_grasping(u.cube_c)
            hit=pre & wrong_touch
            green_touched |= was_upper & u.agent.is_grasping(u.cube_c)
            flags=[active & (rg['stage']==i) for i in range(1,7)]
            flags += [charged,active & wrong_touch,pre,hit,hit & ~rg['red_toppled'],active & rg['valid_release'],
                      active & rg['arm_hit'],active & rg['wrong_block'],active & rg['wrong_block'] & ~rg['arm_hit'] & ~wrong_touch]
            counts+=torch.stack(flags).sum(1)""")
m=once(m,"    return scene","    scene['reward_counts']=counts.tolist()\n    return scene")
compile(m,'sim_readback','exec')
s=once(s,'native_code='+repr(n),'native_code='+repr(m))
compile(s,'queue_smoke','exec');(here/'queue_smoke.py').write_text(s,'utf8')

