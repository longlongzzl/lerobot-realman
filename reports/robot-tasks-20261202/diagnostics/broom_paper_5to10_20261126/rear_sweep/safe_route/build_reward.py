"""Build the route variant from the exact pinned 2 cm baseline implementation."""
from pathlib import Path
import hashlib

here = Path(__file__).resolve().parent
base = (here.parent/'rear_sweep_reward.py').read_bytes()
assert hashlib.sha256(base).hexdigest() == '3a36feeea8885a37da678af44f6455dcdf46a9fb36259f87de15b80722a7cc32'
source = base.decode('utf-8-sig')
def edit(a,b):
    global source
    assert source.count(a)==1,a
    source=source.replace(a,b)

edit('from paper_tensor import scaled_vertices','from paper_tensor import scaled_vertices\nfrom safe_path import route_frame, route_length, intersects, coordinates')
anchor = '        geom.update(tip=tip, waypoint=waypoint, approach_m=torch.linalg.vector_norm(tip-waypoint, dim=1))'
edit(anchor,anchor+"""
        if edge_waypoint:
            frame, goal = route_frame(paper, offsets, direction, sideways, rotation, waypoint)
            start = coordinates(tip, frame)
            geom.update(route_frame=frame, route_start=start, route_goal=goal,
                        approach_m=route_length(start, goal, frame))""")
a = "            previous = torch.linalg.vector_norm(self.previous_tip-geom['waypoint'], dim=1)"
edit(a,"""            record_eligible = active
            if 'route_frame' in geom:
                frame = geom['route_frame']
                start = coordinates(self.previous_tip, frame)
                segment_clear = ~intersects(start, geom['route_start'], *frame[2:])
                approaching = approaching & segment_clear
                record_eligible = approaching
                previous = route_length(start, geom['route_goal'], frame)
            else:
                previous = torch.linalg.vector_norm(self.previous_tip-geom['waypoint'], dim=1)""")
# An approximate envelope only gates route progress; original physical ready,
# contact and stage conditions stay identical between experiments.
edit("        if self.approach_3d:\n            current = geom['approach_m']", "        stage_eligible = approaching\n        if self.approach_3d:\n            current = geom['approach_m']")
edit("arrived = approaching & geom['ready']", "arrived = stage_eligible & geom['ready']")
edit("torch.where(active, torch.minimum(self.closest_approach_m, current)", "torch.where(record_eligible, torch.minimum(self.closest_approach_m, current)")
compile(source,'rear_sweep_reward.py','exec')
(here/'rear_sweep_reward.py').write_text(source,encoding='utf-8')

