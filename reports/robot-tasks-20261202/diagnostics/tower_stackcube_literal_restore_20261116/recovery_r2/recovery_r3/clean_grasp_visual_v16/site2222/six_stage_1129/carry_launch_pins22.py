from pathlib import Path
import hashlib,json
p=Path('/home/lpy/claude_exp/ours_tower_carry_pad_target_s1_22_20261201_r1')
proof=json.loads((p/'CPU_READY.json').read_bytes());s=json.loads((p/'LONG_SPEC.json').read_bytes())
assert all(hashlib.sha256((p/k).read_bytes()).hexdigest()==v for k,v in s['policy_source'].items())
print(json.dumps(dict(id=s['id'],reward=s['reward_version'],ppo_numerics=proof['ppo_numerics'],six_stage=proof['six_stage'],initial=proof['initial']['fresh_initializer'])))
