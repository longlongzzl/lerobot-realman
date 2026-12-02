from pathlib import Path
import json,statistics
A=Path('/data-training/zz/claude_robot_rl/out/pa_grasp_fresh50m_zz_20261126_r1/artifacts')
d={}
for key,n in [('8m','01563'),('11m','02149')]:
 lanes=json.loads((A/('eval_'+n+'.json')).read_text())['lanes']
 d[key]={(x['seed'],x['tile'],x['model_id']):x for x in lanes}
def empty(x):return x['attempts'] and x['attempts'][0]['failure']=='empty_close'
common=[k for k,x in d['8m'].items() if empty(x) and empty(d['11m'][k])]
print(json.dumps(dict(common=len(common),matched={m:dict(reopen=sum(d[m][k]['reopened_after_failure'] for k in common),reclose=sum(d[m][k]['reclosed_after_failure'] for k in common),failure_tick_median=statistics.median(d[m][k]['attempts'][0]['failure_tick'] for k in common)) for m in d},archived_action_traces=[x.name for x in A.iterdir() if x.suffix in ('.npz','.npy')])))

