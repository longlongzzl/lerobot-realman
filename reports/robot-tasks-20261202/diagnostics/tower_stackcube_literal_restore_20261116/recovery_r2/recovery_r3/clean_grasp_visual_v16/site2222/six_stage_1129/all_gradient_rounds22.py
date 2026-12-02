from pathlib import Path
import json,statistics
n=Path('/home/lpy/claude_exp/ours_tower_six_stage_contact_s1_22_20261130_r1/artifacts/native')
xs=[json.loads(l) for l in (n/'original_stack_stats.jsonl').read_bytes().splitlines() if l.strip()]
rr=[r for r in xs if r.get('grad_actor') is not None and r.get('grad_critic') is not None]
def summary(k):
    v=[r[k] for r in rr]
    return dict(min=min(v),median=statistics.median(v),max=max(v),last=v[-1])
print(json.dumps(dict(rounds=len(rr),first=rr[0]['iteration'],last=rr[-1]['iteration'],step=rr[-1]['global_step'],
    actor=summary('grad_actor'),critic=summary('grad_critic'),critic_greater=sum(r['grad_critic']>r['grad_actor'] for r in rr),
    last_record={k:rr[-1][k] for k in ('iteration','grad_actor','grad_critic','lr_critic','lr_actor','approx_kl_last')})))

