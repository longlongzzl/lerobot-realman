"""Measure both checkpoints using the same strict ordering and distances."""
from pathlib import Path

here=Path(__file__).resolve().parent
base=(here.parent/'score_learned_upper.py').read_text('utf8')
for it in (1640,2050,2441):
    source=base.replace('eval_tower_ref_roles_1640_fixed_','eval_tower_ref_roles_%04d_fixed_'%it)
    marker='            ever_xy10=bool('
    assert source.count(marker)==1
    source=source.replace(marker,"""            max_far_z_mm=float(z[hold&(xy>=20)].max()) if np.any(hold&(xy>=20)) else None,
            max_z_gap_mm=float(z[hold].max()),above_target_away=bool(np.any(hold&(xy>=20)&(z>=0))),
            remaining=end-L, """+marker.lstrip())
    compile(source,'score_held_checkpoint','exec')
    (here/('score_held_%04d.py'%it)).write_text(source,'utf8')
