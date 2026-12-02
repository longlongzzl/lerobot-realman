import hashlib,json,os,shutil,subprocess
from pathlib import Path

R=Path('/home/lpy/claude_exp/pa_simple_grasp_102k_22_20261125_r1')
A=R/'artifacts'
Q=Path('/home/lpy/claude_exp_queue_20261027/claude_queue')
def read(p):return json.loads(p.read_text())
rows=[json.loads(l) for l in (Q/'queue.jsonl').read_text().splitlines() if l.strip()]
job=next(x for x in rows if x['id']==R.name)
assert job['status']=='completed' and job['exit_code']==0 and read(Path(job['lease']))['status']=='idle'
w=(R/'continuation_worker.py').read_text().split(' def save_checkpoint(iteration):')[0]
kls=[x for x in w.splitlines() if ('budget.read()' in x or "parent[" in x or 'critic_stage_warmup' in x or 'cold' in x or 'resume_parent' in x or 'global_baseline' in x or 'ENTRY' in x)]
notes=read(A/'GRASP_RETRY_EVAL_grasp_retry_dev64.json')['lanes']
seeds=sorted({x['seed'] for x in notes})
med=subprocess.run(['/home/lpy/anaconda3/envs/maniskill3/bin/python','-B','-c',
 'import PIL,imageio_ffmpeg; from pathlib import Path; print(PIL.__version__);print(str(Path(imageio_ffmpeg.get_ffmpeg_exe())))'],
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONNOUSERSITE='1'),stdout=subprocess.PIPE,stderr=subprocess.PIPE,universal_newlines=True,timeout=25)
out=dict(sha=hashlib.sha256((A/'resume.pt').read_bytes()).hexdigest(),source_counter_checks=kls,
 media=[med.returncode,med.stdout.strip(),med.stderr[-1000:]],fonts=[str(f) for p in ['/usr/share/fonts/truetype/dejavu','/usr/share/fonts/opentype/noto'] for f in Path(p).glob('*Sans*')][:9],
 ffprobe=shutil.which('ffprobe'),gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.total,memory.free,utilization.gpu','--format=csv,noheader,nounits'],universal_newlines=True),
 marks={seed:dict(lift=sum(x['ever_lift'] for x in notes if x['seed']==seed),hold=sum(x['hold_end'] for x in notes if x['seed']==seed),
   recovered=[x['lane'] for x in notes if x['seed']==seed and x['stable_lift_after_retry']]) for seed in seeds})
print(json.dumps(out))

