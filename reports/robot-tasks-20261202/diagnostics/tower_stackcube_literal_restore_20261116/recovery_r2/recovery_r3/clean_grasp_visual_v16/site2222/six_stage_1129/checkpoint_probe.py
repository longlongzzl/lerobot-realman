"""Replay an exact Tower milestone with no optimizer on the available evaluation card."""
from pathlib import Path
import ast,json,subprocess,sys,time,os
h=Path(__file__).resolve().parent
sys.path.insert(0,str(h.parent))
from zz_run import run
it=int(sys.argv[1]);scenes=int(sys.argv[2]) if len(sys.argv)>2 else 2
assert 82<=it<=2441 and (it%82==0 or it==2441) and 1<=scenes<=8
stamp='%04d'%it;step=it*12288;tag='cp'+stamp
job='eval_tower_sixstage_pick_'+tag+'_2222_20261130_r1'
def save(p,x):
    q=p.with_suffix('.pending');q.write_text(json.dumps(x,ensure_ascii=False,indent=2),'utf8');os.replace(q,p)
def script(name,s):compile(s,name,'exec');(h/(name+'.py')).write_text(s,'utf8');return name
def rpc(name):
    res=run('zz',h/(name+'.py'))
    save(h/(name+'.result.json'),res)
    if res['rc']:raise RuntimeError(res.get('stderr','')[-2000:])
    return res['data']
def local(args):
    r=subprocess.run([sys.executable,'-B','-X','utf8']+args,cwd=h,capture_output=True,encoding='utf8')
    if r.returncode:raise RuntimeError((r.stderr+r.stdout)[-2200:])
    return r.stdout
src=(h/'export_early_actor22.py').read_text('utf8')
src=src.replace('milestone_0082.pt','milestone_'+stamp+'.pt').replace('evaluation_0082.json','evaluation_'+stamp+'.json')
src=src.replace('d=torch.load(path,',"""if not path.exists():
    archives=Path('../diag_tower_six_stage_checkpoints_22_20261130').glob('*.json')
    pp=next((x for x in (json.loads(f.read_bytes()) for f in archives) if x['model']==ev['model_digest']),None)
    path=Path(pp['checkpoint']) if pp else a/'resume.pt'
d=torch.load(path,""")
src=src.replace('==1007616','=='+str(step)).replace("==ev['optimizer_steps']==20748","==ev['optimizer_steps']").replace('iteration=82','iteration='+str(it))
f=script('export_'+tag+'actor22',src)
local(['call22.py',f])
src=(h/'build_initial_diagnosis.py').read_text('utf8')
src=src.replace('export_early_actor22.result.json',f+'.result.json').replace('diag_tower_sixstage_early_actor22_20261130','diag_tower_sixstage_'+tag+'_actor22_20261130')
src=src.replace('stage_early_actor2222.py','stage_'+tag+'actor2222.py').replace('queue_first_pick82.py','queue_pick_'+tag+'.py').replace('eval_tower_sixstage_first_pick82_2222_20261130_r1',job)
src=src.replace("'IT=82'","'IT="+str(it)+"'").replace("'seeds=fixed[:4]'","'seeds=fixed[:"+str(scenes)+"]'")
src=src.replace("row['status']","row['status']")
local([script('build_'+tag,src)+'.py'])
rpc('stage_'+tag+'actor2222')
while rpc('queue_pick_'+tag)['status']=='occupied':time.sleep(60)
meta=json.loads((h/(f+'.result.json')).read_bytes())['data']
src=(h/'first_pick_stats.py').read_text('utf8').replace('eval_tower_sixstage_first_pick82_2222_20261130_r1',job).replace('07b4948b89bd5113292c7e9627625cb5654ba8789eebcc8c22b7592db224db51',meta['model']).replace("rec['episodes']==128","rec['episodes']=="+str(scenes*32))
check=script('check_pick_'+tag,src)
while True:
    ans=rpc(check)
    if ans['status']=='completed':assert ans['passed'];break
    if ans['status'] in ('held','failed','cancelled','stopped'):raise ValueError(ans)
    time.sleep(60)
src=(h/'export_pick82.py').read_text('utf8').replace('eval_tower_sixstage_first_pick82_2222_20261130_r1',job)
name=script('export_pick_'+tag,src)
rpc(name)
film=json.loads(local(['save_pick82_movie.py',str(it),'fixed',name+'.result.json']))
out=Path('D:/codex_project/机器人/outputs/Tower_六阶段奖励_20261129')
save(out/('第一抓诊断_'+str(step)+'.json'),dict(step=step,adam=meta['adam'],current=ans,video=film))

