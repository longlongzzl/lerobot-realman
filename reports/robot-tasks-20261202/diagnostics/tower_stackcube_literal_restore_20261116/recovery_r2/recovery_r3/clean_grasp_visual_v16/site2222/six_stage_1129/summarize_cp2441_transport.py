import json,statistics
from pathlib import Path
h=Path(__file__).resolve().parent
bases=h.parent/'red_topple_1127'
roles=json.loads((h/'read_cp2441_roles.result.json').read_bytes())['data']
out={}
for group in ['fixed','heldout']:
    dat=json.loads((bases/('carry_outcome_'+group+'.result.json')).read_bytes())['data'];rows=dat['rows']
    out[group]=dict(roles=roles[group],ordered_grips=dat['ordered_grips'],ordered_lifts=dat['ordered_lifts'],hold_exit=dat['summary']['first_streak_exit'],near20=dat['summary']['ever_xy20'],near20_gate_off_also=dat['summary']['ever_held_xy20_even_if_gate_off'],position_ok=dat['summary']['ever_position_ok'],pose_ok=dat['summary']['ever_pose_even_if_gate_off'],full=dat['full'],
       episode_medians={k:round(statistics.median(r[k] for r in rows),2) for k in ['xy_at_lift_mm','xy_best_mm','max_z_gap_mm','remaining','held_first_streak']},
       reached_goal_height=sum(r['max_z_gap_mm']>=0 for r in rows),
       minimum_xy_best=min(r['xy_best_mm'] for r in rows))
print(json.dumps(out,ensure_ascii=False,indent=2))

