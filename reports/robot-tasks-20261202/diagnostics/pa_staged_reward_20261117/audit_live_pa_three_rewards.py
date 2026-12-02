from pathlib import Path
import json,sys,subprocess,os,hashlib
q=Path('/myhome/lpy/claude_exp_queue_20261027/claude_queue')
j=next(x for x in map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()) if x['id']=='pa_closed20_batched_ledger_7009_20261130_r1')
w=Path(j['workdir']);read=lambda p:json.loads(p.read_bytes())
v=w/'runtime/pick_anything_v11_contact_approach_20261018'
pins=read(w/'INPUT_PINS.json')
out=dict(status=j['status'],stage=read(w/'CONTRACT.json')['training_reward_stage'],pins={},lines={})
for p,patterns in [(w/'train.py',['hs.loader','compute_dense_reward is','training_reward_stage','stage_error','reward_error','expected_raw','opening_target_cost(preheld','v9_reward','pa_stage_fix','pa_fix.install']), (w/'home_task.py',["rest_qpos[:7]","old-info['home_reward']","correction=","return result+correction","result-sum(original_home","compute_dense_reward = reward_with"]), (v/'pick_anything.py',['table_force=','touching=','touching =','force_N','initial_arm_qpos','descent_cost=','return physical_reward','/ 6.0','table_contact','touching_table']), (w/'staged_reward.py',['effective_home =','enabled =']), (v/'grasp_logic.py',['return touching.float','+ 4 * info','fast=','return 2.0*near'])]:
 name=str(p.relative_to(w));out['pins'][name]=hashlib.sha256(p.read_bytes()).hexdigest()==pins[name]
 out['lines'][name]=[str(i)+' '+l.strip()[:290] for i,l in enumerate(p.read_text().splitlines(),1) if any(x in l for x in patterns)]
out['config_steps']=read(w/'BUDGET.json')['training_completed'];print(json.dumps(out))

