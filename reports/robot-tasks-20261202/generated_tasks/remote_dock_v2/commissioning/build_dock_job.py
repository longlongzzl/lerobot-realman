"""Adapt the archived paper experiment to its own, reproducible dock environment."""
import json,shutil,hashlib,zipfile
from pathlib import Path
import numpy as np
import trimesh
from dock_assets import OUT,remote

HERE=Path(__file__).resolve().parent
PROJECT=OUT.parents[1]
TRAIN=HERE.parent/'cup_nesting/train'
OLD=PROJECT/'generated_tasks/cup_nesting_20261130/paper_training/2222_20261201'
CAP=OUT/'training'
TMP=PROJECT/'tmp/remote_dock_v2'

def write(name,s):
    compile(s,name,'exec')
    (CAP/name).write_text(s,encoding='utf-8',newline='\n')

def rename(s):
    for a,b in (('paper_cup_env','paper_dock_env'),('small_cup','remote'),('large_cup','dock'),
                ('cup_parameters','object_parameters'),('native_cup_geometry','native_dock_geometry'),
                ('cup_nesting_paper_s1','remote_dock_paper_s1'),('RM75CupNestingPaper-v1','RM75RemoteDockPaper-v1'),
                ('CupNestingEnv','RemoteDockEnv'),('CUP_PAPER_HOST','DOCK_PAPER_HOST'),('_build_cup','_build_prop')):
        s=s.replace(a,b)
    return s

def build():
    CAP.mkdir(exist_ok=True)
    shutil.copytree(OUT/'assets',CAP/'assets',dirs_exist_ok=True)
    hulls=remote()[1]
    for name,parts in [('remote_body',[hulls[0]]),('remote_buttons',hulls[1:])]:
        mesh=trimesh.util.concatenate([trimesh.convex.convex_hull(v*.001) for v in parts])
        mesh.export(CAP/'assets'/f'{name}.obj')
    source=rename((OLD/'paper_cup_env_r3.py').read_text().split('    def _initialize_episode')[0])
    source=source.replace('tabletop cup nesting','remote control docking').replace('0.255, 0.005','0.255, -0.048')
    source=source.replace("'cup_assets'","'assets'")
    inertia=.083/12*np.array([.042**2+.028**2,.138**2+.028**2,.138**2+.042**2])
    geom=dict(remote=dict(mass_kg=.083,com_m=[0,0,0],inertia_kg_m2=inertia.tolist()),dock={})
    trace=json.loads((TMP/'demo.json').read_text())['trace']
    poses=[]
    for time in (.80,2.0):
        q=np.array(next(row['q7'] for row in trace if row['t']==time))
        q[0]-=np.pi/2
        poses.append(q.tolist())
    source=source.replace("GEOMETRY = json.loads((ASSETS / 'cup_geometry.json').read_text())",
                          f"from dock_reward import DockProgress\nGEOMETRY = {geom!r}\nREADY_Q = {poses!r}")
    source=source.replace('self.object_parameters = {}','self.object_parameters = {}\n        self.pair_scale = self._draw(.90,1.10).reshape(self.num_envs)')
    source=source.replace('signs = self._draw(0.90, 1.10).reshape(self.num_envs)',
        'signs = np.clip(self.pair_scale * self._draw(.98,1.02).reshape(self.num_envs),.90,1.10)')
    source=source.replace('assert len(hulls) == 33','assert len(hulls) == (19 if name=="remote" else 14)')
    a=source.index('            builder.add_visual_from_file')
    b=source.index('            body = builder.',a)
    source=source[:a]+'''            if name == 'remote':
                button = sapien.render.RenderMaterial(base_color=np.r_[1.-.62*colors[i,:3],1.],
                    roughness=float(rough[i]),specular=float(specular[i]),metallic=0.)
                builder.add_visual_from_file(str(ASSETS/'remote_body.obj'),scale=[scale]*3,material=visual)
                builder.add_visual_from_file(str(ASSETS/'remote_buttons.obj'),scale=[scale]*3,material=button)
            else:
                builder.add_visual_from_file(str(ASSETS/'dock.obj'),scale=[scale]*3,material=visual)
'''+source[b:]
    source=source[:source.index('        self.last_step =')]+'        self.progress=DockProgress(self.num_envs,self.device)\n\n'
    write('paper_dock_env.py',source+(HERE/'env_methods.txt').read_text())

    entry=rename((OLD/'paper_entry_r4.py').read_text()).replace('RM75 cup nesting','RM75 remote docking')
    entry=entry.replace('len(group) == 33','len(group) == (19 if name=="remote" else 14)')
    entry=entry.replace('SEED = 113001','SEED = 120117')
    entry=entry.replace("                metrics[tag] = scalar",'''                if tag.startswith('eval/'):
                    with Path('EVAL_EVENTS.jsonl').open('a') as target:
                        target.write(json.dumps(dict(train_steps=int(step), metric=tag, value=scalar))+'\\n')
                else:
                    metrics[tag] = scalar''')
    write('paper_entry.py',entry)
    for n in ('run_paper.py','run_training_paper.py','camera_contract.py','site_runtime_entry.py'):
        shutil.copy2(TRAIN/n,CAP/n)
    shutil.copy2(OLD/'first_update_probe_r3.py',CAP/'first_update_probe.py')
    shutil.copy2(HERE/'dock_reward.py',CAP/'dock_reward.py')
    pipeline=(TRAIN/'run_pipeline.py').read_text().replace('CUP_NESTING','REMOTE_DOCK')
    pipeline+="""
    weights=list(Path('runs').glob('remote_dock_paper_s1_*/final_ckpt.pt'))
    assert len(weights)==1, weights
    with Path('final_eval.log').open('xb') as stream:
        subprocess.run([sys.executable,'-B','-u','evaluate_dock.py',str(weights[0]),'TRAIN_CONFIG.json','final_eval'],
                       stdout=stream,stderr=subprocess.STDOUT,check=True)
"""
    write('run_pipeline.py',pipeline)
    ev=(TRAIN/'evaluate_cups.py').read_text().replace('cup task evidence','dock task evidence')
    a=ev.index('SIGNALS =');b=ev.index('def ffmpeg_program')
    ev=ev[:a]+'''SIGNALS=('phase','stable_steps','success','reach_m','depth_m')

def summarize(trace):
    def first(mask):
        hits=np.flatnonzero(mask)
        return int(hits[0]+1) if hits.size else None
    return dict(first_grasp=first(trace['phase']>=1),first_held_lift=first(trace['phase']>=2),
                first_insert=first(trace['phase']>=3),first_stable_seat=first(trace['phase']>=4),
                success_at_end=bool(trace['success'][-1]),min_reach_m=float(trace['reach_m'].min()))

'''+ev[b:]
    ev=ev.replace("'radial_gap_m', ","").replace("                                          clearance - info['xy_error_m'],\n",'')
    a=ev.index('            clearance ='); b=ev.index('            steps =',a)
    write('evaluate_dock.py',(ev[:a]+ev[b:]).replace('cup_policy_rollout','dock_policy_rollout').replace('CUP_EVAL','DOCK_EVAL'))
    for n,path in {'stack_parent.py':'claude_runs_20261023/deliver/stack/runtime_standard_material/source/task_source.py',
                   'std_patch.py':'claude_runs_20261023/deliver/stack/runtime_standard_material/scripts/std_patch.py',
                   'abs_gripper.py':'claude_runs_20261023/deliver/stack/runtime_standard_material/scripts/abs_gripper.py',
                   'ppo_rgb.py':'claude_runs_20261023/union8/ppo_rgb.py',
                   'physx_readonly_runtime.py':'diagnostics/tower_stack_abs_train_20261113/candidate/physx_readonly_runtime.py'}.items():
        shutil.copy2(PROJECT/path,CAP/n)
    assert hashlib.sha256((CAP/'ppo_rgb.py').read_bytes()).hexdigest()=='45368e05a7da0b9658019c677d26be1b48a6aff879a728f0d0e6082a399ec939'
    shutil.copy2(OUT/'contact_reward_audit.json',CAP/'contact_reward_audit.json')
    print('Capsule',len([p for p in CAP.rglob('*') if p.is_file()]))
if __name__=='__main__': build()
