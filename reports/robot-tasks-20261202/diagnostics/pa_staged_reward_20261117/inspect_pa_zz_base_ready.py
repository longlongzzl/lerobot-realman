from pathlib import Path
import json
B=Path('/data-training/zz/claude_robot_rl');q=B/'out/dispatcher_ops16'
a=list(map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()));j=next(x for x in reversed(a) if x.get('status')=='completed' and 'drawer_p26_natural_grasp' in x['id'])
print({k:v for k,v in j.items() if k not in ['transfer_manifest','command','env','authorization'] and not isinstance(v,(dict,list))})
for p in [B/'assets/reference7009/lerobot-sim2real/test2017', B/'assets/reference7009/lerobot-sim2real/wood_texture_650']:
 print(p,sum(1 for f in p.rglob('*') if f.suffix.lower() in {'.jpg','.png','.jpeg','.bmp','.webp'}))
print([str(x) for x in (B/'out/pa640_main_20261109/payload').iterdir()][:20])

