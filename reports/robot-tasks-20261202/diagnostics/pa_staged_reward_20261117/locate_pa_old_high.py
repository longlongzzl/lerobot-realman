from pathlib import Path
import hashlib,json
w=Path('/home/lpy/claude_exp/pa_home_splitclip_20261101')
for p in w.rglob('*.pt'):
 if '48' in p.name or 'final' in p.name or 'latest' in p.name:print(str(p),hashlib.sha256(p.read_bytes()).hexdigest())

