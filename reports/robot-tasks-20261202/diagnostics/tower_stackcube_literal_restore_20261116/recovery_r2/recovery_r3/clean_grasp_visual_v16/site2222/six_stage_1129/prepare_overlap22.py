from pathlib import Path
import base64,zlib,sys
h=Path(__file__).resolve().parent
f=(h/'placement_geometry22.txt').read_text('utf8')
f=f.replace('                if over_lost:',"""                if over_lost:
                    c['first_unheld_physically_open']+=int(rel['physical_opening'][e+1,i]>=.65)
                    c['opening_progress_or_open']+=int(rel['physical_opening'][e+1,i]>=.65 or rel['physical_opening'][e+1,i]>rel['physical_opening'][e,i]+.005)""")
for group in ('baseline_fixed','baseline_heldout'):
    b=base64.b64encode(zlib.compress(('IT=2441;GROUP='+repr(group)+'\n'+f).encode()))
    code="import subprocess,sys,base64,zlib\nsys.exit(subprocess.run(['/home/lpy/anaconda3/envs/maniskill3/bin/python','-B','-'],input=zlib.decompress(base64.b64decode("+repr(b)+"))).returncode)\n"
    (h/('overlap_'+group+'.py')).write_text(code,'utf8')

