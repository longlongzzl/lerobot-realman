from pathlib import Path
import json,hashlib,shutil,subprocess
base=Path('/myhome/lpy/claude_exp_queue_20261027')
jobs=[json.loads(x) for x in (base/'claude_queue/queue.jsonl').read_text().splitlines() if x]
control=next(j for j in jobs if j['id']=='ours_pick_dense_home_decay1_finetune_7009_20261201_r1')
root=Path(control['workdir'])
src={n:(root/n).read_text() for n in ['train.py','task.py','reflong_grasp_reward.py','dense_episode_home.py','benchmark_trace.py','FINETUNE_PLAN.json']}
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
print(json.dumps(dict(state={k:control.get(k) for k in ('id','status','exit_code','workdir','model_training_cap','observed_peak_mib','allowed_gpus','preferred_gpu','gpu','short_total_evaluation_lane_controls','max_runtime_seconds','start_time','finished_at','output_ceiling_bytes','require_empty_gpu')}, files=src,
 gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.used,utilization.gpu','--format=csv,noheader']).decode().splitlines(),free_gib=shutil.disk_usage(base).free/2**30,
 parent_sha=sha(root/'parent_model.pt'), recent=[(j['id'],j.get('status'),j.get('gpu')) for j in jobs if j.get('status') in ('queued','leased','running','starting')][-15:],
 existing=[j['id'] for j in jobs if 'home_liftshare' in j['id']])))
