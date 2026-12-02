from pathlib import Path
here=Path(__file__).resolve().parent
def edit(f,a,b):
    p=here/f;s=p.read_text('utf8');assert s.count(a)==1,a;p.write_text(s.replace(a,b),'utf8')
edit('build_runtime.py',"compile(factory,'full_task_factory.py','exec')",'''factory=once(factory,"                    self._elapsed_steps[all_ids]=0",
             "                    self._elapsed_steps[all_ids]=0\\n                    if hasattr(self,'_stack_pairs'):\\n                        self._stack_pairs.reset(all_ids)\\n                    if hasattr(self,'_released_lower'):\\n                        self._released_lower.reset(all_ids)")
compile(factory,'full_task_factory.py','exec')''')
edit('build_stage.py',"save('native_reference_gate.py',gate)",'''gate=once(gate,"raise ValueError('actual initial reward does not match the six-stage initial reward')",
             "raise ValueError(('initial six-stage readback mismatch', actual.tolist(), expected.tolist(),u._elapsed_steps.tolist(),u._stack_pairs.last_pair_rewards['collision'].tolist()))")
save('native_reference_gate.py',gate)''')
edit('build_stage.py',"new='six_stage_contact_s1_2222_20261129_r1'","new='six_stage_contact_s1_2222_20261129_r2'")
edit('build_smoke.py','codex_tower_six_stage_contact_s1_2222_20261129_r1','codex_tower_six_stage_contact_s1_2222_20261129_r2')
for f in ('build_smoke.py','check_smoke.py','smoke_progress.py'):
    edit(f,'eval_tower_sixstage_reward_readback_2222_20261129','eval_tower_sixstage_reward_readback_2222_20261129_r2')

