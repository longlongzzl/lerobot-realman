from pathlib import Path
import json
B=Path('/data-training/zz/claude_robot_rl')
p=B/'out/pa_v9r_s3_telemetry640_20261109'
print((p/'pa_bootstrap.py').read_text()[:5000])
print((p/'RUNTIME_SPEC.json').read_text()[:2500])
q=B/'out/dispatcher_ops16';a=list(map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()));row=next(x for x in reversed(a) if x.get('status')=='completed' and 'drawer' in x['id'] and 'p26' in x['id']);print({k:v for k,v in row.items() if k in ['command','env','kind','host','priority','preferred_gpu','allowed_gpus','workdir','max_runtime_seconds','peak_mib','measured_peak_mib']})
print((B/'env.sh').read_text()[:2000])
