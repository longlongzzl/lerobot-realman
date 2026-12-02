from pathlib import Path
import zipfile,pickletools,json
w=Path('/myhome/lpy/pa_relocated_acquire_first_20261117_r1/mirror/pa_lift_credit_s1_long_7009_20261119_r1/artifacts')
with zipfile.ZipFile(w/'resume.pt') as z:
 f=next(f for f in z.namelist() if f.endswith('data.pkl')); it=iter(pickletools.genops(z.read(f)))
 for op,arg,pos in it:
  if isinstance(arg,str) and arg in ('iteration','absolute_iteration','iterations','model_digest','global_step','round','training_completed'):
   seq=[]
   for _ in range(3):
    op,v,_=next(it);seq.append((op.name,str(v)[:100]))
   print(arg,seq)
print([p.name for p in w.glob('*.json') if any(a in p.name.lower() for a in ['checkpoint','result','resume','final'])][-15:])
