from pathlib import Path
w=Path('/myhome/lpy/pa_relocated_acquire_first_20261117_r1/mirror/pa_lift_credit_s1_long_7009_20261119_r1');s=(w/'continuation_worker.py').read_text().splitlines()
for i,l in enumerate(s):
 if any(k in l for k in ('opening_target_cost','reward_error','credit_cost','policy_advantage(','minibatch_weights(','pgweights','task_validator','before_per_sample','normalized','out[1]','env.step(')):print(i+1,l[:500])
for i in range(133,157):print(i+1,s[i][:500])
print((w/'home_task.py').read_text()[-1700:])

