import ast
from pathlib import Path
t=ast.parse(Path('queue_pad_native_ordered.py').read_text('utf8'))
code=next(n.value.value for n in t.body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='native_code')
print('\n'.join(l[:250] for l in code.splitlines() if any(k in l.lower() for k in ['movie','video','frames','mp4','model_sha','receipt'])))

