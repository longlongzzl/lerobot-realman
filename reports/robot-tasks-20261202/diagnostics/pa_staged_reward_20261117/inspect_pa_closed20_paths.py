from pathlib import Path
import sys,json
w=Path('/myhome/lpy/pa_relocated_acquire_first_20261117_r1/mirror/pa_lift_credit_s1_long_7009_20261119_r1');s=(w/'continuation_worker.py').read_text().splitlines()
print('\n'.join(s[:12]+s[44:60]));q=Path('/myhome/lpy/claude_exp_queue_20261027/claude_queue');sys.path.insert(0,str(q));import unified_dispatcher as d
print('mem',d.mem(),d.storage_ok()); print('support', (w/'support.py').read_text()[:550])
print('v8homehash',__import__('hashlib').sha256((w/'home_task.py').read_bytes()).hexdigest())
print([x.name for x in w.parent.iterdir() if 'simple_grasp' in x.name]); print(s[148][:300])

