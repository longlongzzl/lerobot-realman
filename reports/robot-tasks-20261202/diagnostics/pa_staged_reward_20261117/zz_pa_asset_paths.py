from pathlib import Path
import json
B=Path('/data-training/zz/claude_robot_rl')
S=B/'out/pa_v9r_s3_telemetry640_20261109'
j=json.loads((S/'RUNTIME_SPEC.json').read_text());print(j.get('required_environment'))
for k in ['asset_root','payload']:
 p=Path(j[k]);print(k,p.exists(),[n for n in ['urdf','texture','move.glb'] if (p/n).exists()])
p=B/'assets/reference7009/lerobot-sim2real';print([x.name for x in p.iterdir() if 'texture' in x.name or 'test2017' in x.name or 'green' in x.name])
q=B/'out/dispatcher_ops16';a=(q/'unified_dispatcher.py').read_text().splitlines()
for i,l in enumerate(a):
 if l.startswith(('def verified','def admission','def disk','def allowed')):print('\n'.join(a[i:i+23]))

