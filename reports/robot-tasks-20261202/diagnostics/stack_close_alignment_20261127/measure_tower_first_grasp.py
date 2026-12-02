"""Extract the first red grasp from the archived Tower 3.02M physical rollouts."""
from pathlib import Path
import hashlib
import json

import numpy as np

def analyze(root):
    report=json.loads((root/"REPORT.json").read_bytes())
    assert report["step"]==3022848 and report["optimizer_steps"]==0
    records=[]
    for scene in report["scenes"]:
        if scene["mode"]!="mean":
            continue
        path=root/scene["trace"]
        assert hashlib.sha256(path.read_bytes()).hexdigest()==scene["sha"]
        with np.load(path) as trace:
            values=trace["trace"]
            fields=trace["fields"].tolist()
            mean=trace["means"][...,7]
        def field(name):
            return values[...,fields.index(name)]
        error=np.stack([field("tcp_"+axis)-field("red_"+axis) for axis in "xyz"],axis=-1)
        clean=(field("red_grip")>.5)&(field("table_touch")<.5)
        assert mean.shape==clean.shape
        three=clean[:-2] & clean[1:-1] & clean[2:]
        for lane in range(clean.shape[1]):
            events=np.flatnonzero(three[:,lane])
            first=int(events[0]) if len(events) else None
            row=dict(seed=scene["seed"],lane=lane,first_grasp_control=first,
                     initial_jaw_mean=float(mean[0,lane]))
            if first is not None and first>0:
                before=error[first-1,lane]
                positives=np.flatnonzero(mean[:first+1,lane]>0)
                row.update(
                    mean_on_first_grasp_action=float(mean[first,lane]),
                    prior_tcp_xyz_error_mm=(before*1000).tolist(),
                    prior_tcp_distance_mm=float(np.linalg.norm(before)*1000),
                    first_positive_action_control=int(positives[0]) if len(positives) else None)
            records.append(row)
    grabbed=[x for x in records if x.get("prior_tcp_distance_mm") is not None]
    return dict(checkpoint=report["model"],steps=report["step"],episodes=len(records),
                grasp3=len(grabbed),
                jaw_mean_at_reset_median=float(np.median([x["initial_jaw_mean"] for x in records])),
                jaw_mean_first_grasp_median=float(np.median([x["mean_on_first_grasp_action"] for x in grabbed])),
                tcp_distance_before_grasp_median_mm=float(np.median([x["prior_tcp_distance_mm"] for x in grabbed])),
                tcp_z_relative_to_cube_before_grasp_percentiles_mm=np.percentile([x["prior_tcp_xyz_error_mm"][2] for x in grabbed],[10,50,90]).tolist(),
                first_grasp_control_median=float(np.median([x["first_grasp_control"] for x in grabbed])),
                first_close_control_median=float(np.median([x["first_positive_action_control"] for x in grabbed if x["first_positive_action_control"] is not None])),
                rows=records)

if __name__=="__main__":
    import sys
    result=analyze(Path(sys.argv[1]))
    Path("TOWER_GRASP_ACTIONS.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="rows"}))
