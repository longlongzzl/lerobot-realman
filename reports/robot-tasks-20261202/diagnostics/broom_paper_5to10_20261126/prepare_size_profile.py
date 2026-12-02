"""Build the 5–10 cm variant from a completed sweep run's pinned sources."""
import ast
import hashlib
import json
import os
import shutil
from pathlib import Path

from paper_size_profile import DIAMETER_M, ENV_ID


def prepare(source, target, manifest):
    source, target = Path(source).resolve(), Path(target).resolve()
    if source == target or target.exists():
        raise ValueError('Choose a new variant directory')
    target.mkdir(parents=True)
    for name, expected in manifest.items():
        if name in {'BUDGET.json','RELEASE.json','CPU_STAGE.json','ZZ_RUNTIME_ENV.json','NATIVE_2222_ENV.json','PROGRESS_READY.json'}:
            continue
        p = source/name
        if hashlib.sha256(p.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Source differs from the run manifest: {name}')
        dest = target/name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.suffix == '.pt':
            os.link(p, dest)
        elif p.parent == source and p.suffix == '.json':
            dest.write_text(p.read_text().replace(source.name, target.name))
        else:
            shutil.copy2(p, dest)

    shutil.copy2(Path(__file__).with_name('paper_size_profile.py'), target/'paper_size_profile.py')
    def edit(name, old, new):
        path = target/name
        text = path.read_text()
        if text.count(old) != 1:
            raise ValueError(f'Unexpected source in {name}: {old}')
        text = text.replace(old,new)
        ast.parse(text)
        path.write_text(text)

    edit('paper_randomization.py', 'from scipy.spatial import ConvexHull',
         'from scipy.spatial import ConvexHull\nfrom paper_size_profile import DIAMETER_M')
    edit('paper_randomization.py', 'diameter_min_m: float = 0.02', 'diameter_min_m: float = DIAMETER_M[0]')
    edit('paper_randomization.py', 'diameter_max_m: float = 0.06', 'diameter_max_m: float = DIAMETER_M[1]')
    edit('env.py','outer-diameter2to6cm','outer-diameter5to10cm')
    edit('near_highwater_training_integration.py',"plan['diameter_m']==[.02,.06]",
         "tuple(plan['diameter_m'])==DIAMETER_M")
    edit('near_highwater_training_integration.py','import torch','import torch\nfrom paper_size_profile import DIAMETER_M')
    edit('ablation_hooks.py','diameter_m=[.02,.06]',"diameter_m=PLAN['diameter_m']")
    edit('train.py',"kw.update(paper_dr={'seed':20261112 if evaluate else 20261117},",
         "lo, hi = PLAN['diameter_m']\n        kw.update(paper_dr={'seed':20261112 if evaluate else 20261117, 'diameter_min_m':lo, 'diameter_max_m':hi},")
    # This is the reset hook that consumes the native XY draws. All downstream
    # ledgers and height correction then see the supported position from the start.
    old = '        self.paper.set_pose(Pose.create_from_pq(p=pos))'
    edit('runtime/RM75_sweep_table_v15.py',old,
         "        if hasattr(self, 'paper_dr'):\n            from paper_size_profile import tabletop_xy\n"
         "            pos[:,:2] = tabletop_xy(fraction, self.PAPER_BOUNDS, self.layout['desk_center'], self.layout['desk_half_xy'],\n"
         "                                    self.paper_local_vertices[env_idx], self.paper_scales[env_idx])\n"+old)
    for name in manifest:
        if name.endswith('.py'):
            path = target/name
            text = path.read_text()
            if 'RM75SweepTableS2PaperDR26-v1' in text:
                text=text.replace('RM75SweepTableS2PaperDR26-v1',ENV_ID)
                ast.parse(text)
                path.write_text(text)
    plan_path = target/'TRAINING_PLAN.json'
    plan = json.loads(plan_path.read_text())
    plan.update(diameter_m=list(DIAMETER_M), group_root=str(target), new_execution_namespace=target.name,
                new_canonical_job=target.name, experiment=plan['experiment']+'_diameter5to10cm')
    plan_path.write_text(json.dumps(plan,indent=2))
    for name in ('checks','tmp','learner','native_readbacks','cache'):
        (target/name).mkdir(exist_ok=True)

