from pathlib import Path

here=Path(__file__).resolve().parent
source=here.parent/'upper_trace_candidate/role_policy_candidate/full_task_factory.py'
def once(text, before, after):
    assert text.count(before)==1,before
    return text.replace(before,after)
factory=source.read_text('utf8')
factory=once(factory,"self._released_lower.observe(self._elapsed_steps,info['phase_current'])",
             "self.compute_dense_reward(None,None,info)")
factory=once(factory,"info.update(g);info['success']=success","info.update(g);info['success']=success\n            info['gripper_cube_contacts']=touch")
factory=once(factory,"                    self._elapsed_steps[all_ids]=0",
             "                    self._elapsed_steps[all_ids]=0\n                    if hasattr(self,'_stack_pairs'):\n                        self._stack_pairs.reset(all_ids)\n                    if hasattr(self,'_released_lower'):\n                        self._released_lower.reset(all_ids)")
compile(factory,'full_task_factory.py','exec')
(here/'full_task_factory.py').write_text(factory,'utf8')

