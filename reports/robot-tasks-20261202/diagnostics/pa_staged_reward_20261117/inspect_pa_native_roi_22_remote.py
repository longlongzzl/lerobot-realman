from pathlib import Path
S=Path('/home/lpy/claude_exp/pa_home_splitclip_20261101/pick_anything_v11_contact_approach_20261018')
V=Path('/home/lpy/claude_exp/pa_cp3062_policy_rgb_22_20261126_r1')
for f, spans in [(S/'parent_v52.py',[(1180,1254)]),(S/'ppo_rgb_pick_anything_v1.py',[(32,116),(430,520)]),(V/'replay_worker.py',[])]:
    lines=f.read_text().splitlines()
    print(str(f))
    inds=[i for a,b in spans for i in range(a-1,b)] if spans else sorted({j for i,l in enumerate(lines) if any(k in l for k in ['def reset(', 'def step(', 'def sample(', 'def private(', 'restore_rng(', 'capture_rng(', 'get_obs', 'classify_rollout','def save(', 'def main(', 'from record_', 'extractors','initial_state']) for j in range(max(i-2,0),min(i+9,len(lines)))})
    print(*(str(i+1)+' '+lines[i] for i in inds),sep='\n')
