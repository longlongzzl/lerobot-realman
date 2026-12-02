"""Apply two reviewed changes to the Tower environment used by all training and inference entry points."""
from pathlib import Path

here=Path(__file__).resolve().parent
research=here.parents[2]/'transport_research_20261122'
source=(research/'phase_handoff_candidate/full_task_factory.py').read_text('utf8')
old="""            return dict(dist_to_rest_qpos=target-self.rest_qpos[:target.shape[-1]])"""
new="""            from release_history import ReleaseHistory
            if not hasattr(self,'_released_lower'):
                self._released_lower=ReleaseHistory(self._elapsed_steps)
            if 'phase_current' in info:
                self._released_lower.observe(self._elapsed_steps,info['phase_current'])
            return dict(dist_to_rest_qpos=target-self.rest_qpos[:target.shape[-1]],
                        released_lower_history=self._released_lower.ready[:,None].to(target.dtype))"""
assert source.count(old)==1
source=source.replace(old,new)
old="""        def _initialize_episode(self,env_idx,options):
            super()._initialize_episode(env_idx,options)"""
new="""        def _initialize_episode(self,env_idx,options):
            if hasattr(self,'_released_lower'):self._released_lower.reset(env_idx)
            super()._initialize_episode(env_idx,options)"""
assert source.count(old)==1
source=source.replace(old,new)
compile(source,'full_task_factory','exec')
(here/'full_task_factory.py').write_bytes(source.encode())
