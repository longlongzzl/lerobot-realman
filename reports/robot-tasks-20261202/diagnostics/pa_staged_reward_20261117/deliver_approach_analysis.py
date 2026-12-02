import json, math, statistics
from pathlib import Path

here = Path(__file__).resolve().parent
def data(name):
    receipt = json.loads((here / (name + "_22.json")).read_text(encoding="utf-8"))
    assert receipt["rc"] == 0, receipt["stderr"]
    return receipt["data"]

a = data("poll_approach_probe")
b = data("poll_tcp_measure")
for job in (a, b):
    assert job["status"] == "completed" and job["exit"] == 0
    assert job["ledger"]["evaluation_completed"] == 5120
    assert job["ledger"]["optimizer_attempted"] == 0 and job["APPROACH_RESULT"]["matched_all_events"]
assert a["APPROACH_RESULT"]["model_digest"] == b["APPROACH_RESULT"]["model_digest"]
comparison = data("summarize_approach_response")
for group in comparison.values():
    group["early_angle_degrees"] = [math.degrees(math.acos(max(-1.,min(1.,x)))) for x in group["early_cosine"]]
    group["mean_arm_change_when_object_masked"] = statistics.mean(group["object"])
    group["mean_visible_pixels"] = statistics.mean(group["visible"])
review = dict(seed=300104, checkpoint=3062, mode="true object box for every visible object, ordinary unmasked RGB actions executed",
              probe="same observation at steps 0,8,16 and every 8 steps thereafter; fixed object and gripper boxes; grey replacement of segmented pixels; seven-joint action Euclidean distance",
              comparison_notes="early angles compare summed XY fingertip motion over first 24 controls to initial horizontal error; distance in meters except named cm/mm fields; groups are 3 no-attempt lanes and 7 lifted lanes, selected after rollout",
              visual_response=comparison,geometry=data("analyze_approach_xyz"), approach=a["APPROACH_RESULT"],tcp=b["APPROACH_RESULT"])
out=here.parents[1]/"outputs"/"PA_CP3062_ROI_DIAGNOSTIC_20261126"/"APPROACH_ANALYSIS.json"
out.write_text(json.dumps(review,ensure_ascii=False,indent=2),encoding="utf-8")
for i in [2,6,12]:print(i+1,b["APPROACH_RESULT"]["lanes"][i]["tcp_check"])
for k,g in comparison.items():print(k,g["mean_arm_change_when_object_masked"],g["mean_visible_pixels"],g["early_angle_degrees"])

