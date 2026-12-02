"""Keep selected real PPO inputs from the formal evaluation on its allocated GPU."""
from pathlib import Path
import numpy as np

class FormalCameraSamples:
    def __init__(self):
        self.images=[]
        self.states=[]
        self.actions=[]
        self.active=[]
        self.ticks=[]

    def capture(self, step, obs, action, active):
        if step%4:return
        # The existing evaluation computes this action from this pre-action observation.
        self.images.append(obs['rgb_0'].detach().cpu().numpy().copy())
        self.states.append(obs['state'].detach().cpu().numpy().copy())
        self.actions.append(action.detach().cpu().numpy().copy())
        self.active.append(active.detach().cpu().numpy().copy())
        self.ticks.append(step)

    def finish(self, folder, iteration, seed, quality, success):
        f=Path(folder)/'camera'
        f.mkdir(exist_ok=True)
        lower=np.asarray(quality['placement10_flags'])[:,0]
        green=np.asarray(quality['grasp3_flags'])[:,1]
        raised=np.asarray(quality['stable_lift4cm10_flags'])[:,0]
        full=np.asarray(success,dtype=bool)
        # Preserve fixed lanes and select two examples from this exact formal evaluation.
        cases=[int(np.flatnonzero(x)[0]) for x in (full,lower&green,lower,raised) if x.any()]
        selected=list(dict.fromkeys([0,1,*cases,2,3]))[:4]
        scenes=np.stack([x[selected] for x in self.images])
        assert scenes.dtype==np.uint8 and scenes.shape[1:]==(4,128,128,3)
        # Keep only genuine pre-action camera inputs. The viewer can freeze finished lanes.
        path=f/('inputs_%04d_%d.npz'%(iteration,seed));temp=path.with_suffix('.pending')
        with temp.open('wb') as out:
            np.savez_compressed(out,rgb=scenes,state=np.stack([x[selected] for x in self.states]),
                action=np.stack([x[selected] for x in self.actions]),active=np.stack([x[selected] for x in self.active]),
                lanes=selected,tick=self.ticks,full=full[selected],lower=lower[selected],green=green[selected])
        temp.replace(path)
