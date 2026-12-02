from pathlib import Path
import base64,zipfile,io
D=Path.cwd()
d=Path('../../tmp/pa_fresh50m_zz')
s=(d/'train.py').read_text(encoding='utf-8')
s=''.join(x for x in s.splitlines(keepends=True) if 'constructed_digest=model_digest' not in x)
(d/'train.py').write_text(s,encoding='utf-8')
buf=io.BytesIO()
with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
 for f in d.glob('*.py'):
  if f.name not in ['build.py','continuation_worker.py'] and not f.name.startswith(('CPU','check','phase_adapt','continuation_cpu','home_task_TEXT','BASE_')):z.write(f,f.name)
 for f in (d/'runtime').rglob('*'):
  if f.is_file() and (f.suffix in ['.py','.json']):z.write(f,str(f.relative_to(d)))
 z.write(d/'FRESH.json','CONTRACT.json')
Path('stage_pa50m_zz.py').write_text(Path('pa50m_stage_template.py').read_text().replace('PAYLOAD64',base64.b64encode(buf.getvalue()).decode()),encoding='ascii')
