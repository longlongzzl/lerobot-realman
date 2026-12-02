from pathlib import Path
import json
base=Path('/data4/py/codex_tower_green_postlift_stack_s1_2222_20261126_r1')
a=base/'artifacts';n=a/'native'
out={}
for key in ('FIRST_ACTUAL_POLICY_BATCH','FIRST_ONPOLICY_RECOMPUTATION','INITIALIZATION','TRAIN_START_HOME','NATIVE_REWARD_GATE'):
    p=n/(key+'.json')
    if p.exists():
        j=json.loads(p.read_bytes())
        out[key]={k:v for k,v in j.items() if k in ('passed','model_step','old_policy_loaded','old_RNG_loaded','old_Adam_loaded','optimizer_states','optimizer_steps','fresh_CPU_model_sha256','max_actual_target_error','policy_actions','reward_version','reward_max_abs_error','actual_batch','effective_gripper_std','max_abs_logprob_difference','actual_original_first_minibatch')}
for name in ('native.log','supervisor.log'):
    path=a/name
    if path.exists():
        with path.open('rb') as f:
            f.seek(0,2);f.seek(max(0,f.tell()-1200));out[name]=f.read().decode(errors='replace')
print(json.dumps(out))
