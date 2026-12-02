from pathlib import Path
b=Path('/myhome/lpy/pa_relocated_acquire_first_20261117_r1/mirror')
w=b/'pa_home_splitclip_20261101'
for f in ['std_patch.py','asset_cache.py','runtime_audit.py']:
 s=(w/f).read_text().splitlines();print(f,'\n'.join(s[:26])[-950:])
print([p.name for p in w.iterdir() if p.suffix=='.py'][:40])

