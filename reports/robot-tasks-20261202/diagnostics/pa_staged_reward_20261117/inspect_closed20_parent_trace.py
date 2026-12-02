from pathlib import Path
p=Path('/myhome/lpy/pa_relocated_acquire_first_20261117_r1/mirror/pa_lift_credit_s1_long_7009_20261119_r1/artifacts')
for f in p.glob('*'):
 if any(k in f.name.lower() for k in ['eval','2262','trace','final','periodic']):print(f.name, [x.name for x in f.iterdir()][:5] if f.is_dir() else f.stat().st_size)

