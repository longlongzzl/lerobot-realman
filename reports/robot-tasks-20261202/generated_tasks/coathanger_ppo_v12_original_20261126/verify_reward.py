"""Check verbatim extraction, physical geometry and rescore saved delta-control observations."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import torch

from build_core import DIGEST, HERE, REFERENCE, export
from hanger_reward import RewardState, install
from v12_reward_core import V12

def vector(values):
    return torch.tensor(values, dtype=torch.float32).reshape(1, -1)

def actor(p):
    return SimpleNamespace(pose=SimpleNamespace(p=vector(p), q=vector([1, 0, 0, 0])),
                           linear_velocity=vector([0, 0, 0]), angular_velocity=vector([0, 0, 0]))

class Fixture:
    num_envs, device = 1, "cpu"

    def __init__(self):
        self.hanger = actor([0, 0, .006])
        self.hook, self.pegboard = actor([.3, .2, .25]), actor([.3, .24, .25])
        self.table_scene = SimpleNamespace(table=actor([0, 0, 0]))
        self.agent = SimpleNamespace(
            tcp_pos=vector([.045, -.021553, .011515]), tcp_pose=actor([0, 0, 0]).pose,
            finger1_link=actor([0, 0, 0]), finger2_link=actor([0, 0, 0]),
            finger1_pad=actor([.045, -.042, .015]), finger2_pad=actor([.045, 0, .015]),
            is_grasping=lambda obj: torch.tensor([self.held]))
        self.contact = {}
        self.scene = SimpleNamespace(get_pairwise_contact_forces=lambda a,b:
                                     vector([self.contact.get((id(a),id(b)), 0.), 0., 0.]))
        self.agent.tcp_pose.q = vector([0, 1, 0, 0])
        self.held = False

    def _initialize_episode(self, env_idx, options): pass
    def _after_control_step(self): pass

def fixture():
    install(Fixture)
    f = Fixture()
    init = lambda: f._initialize_episode(torch.tensor([0]), {})
    init()
    action = torch.zeros((1,8))
    def step():
        f._after_control_step()
        actual = {}
        value = f.compute_dense_reward(None, action, actual)
        assert torch.equal(value / 12., f.compute_normalized_dense_reward(None, action, {}))
        return float(value)
    step()
    st = f._historical_reward
    assert st.metrics["tcp_to_grasp_dist"].item() < 1e-6
    assert abs(st.metrics["hanger_pregrasp_pos"][0,2].item() - .011515) < 1e-6
    assert abs(st.metrics["hanger_pad_target_pos"][0,2].item() - .015) < 1e-6
    actions = {}
    for label, a in (("open",-1.),("neutral",0.),("close",1.)):
        action[:,-1] = a
        actions[label] = step()
    assert actions["close"] > actions["neutral"] > actions["open"]
    action.zero_()
    f.held = True
    table = (id(f.hanger), id(f.table_scene.table))
    f.contact[table] = .1
    table_score = step()
    f.contact[table] = 0.
    lifts = {}
    for height in (.012,.032,.062):
        f.hanger.pose.p[:,2] = .006 + height
        lifts[str(height)] = step()
    assert table_score < lifts["0.012"] < lifts["0.032"] < lifts["0.062"]
    assert st._has_been_grasped.item()
    init()
    assert not st._has_been_grasped.item() and st._stable_hang_steps.item() == 0
    return dict(action_order=actions,grasp_table=table_score,held_clear_by_height_m=lifts,
                tcp_offset_m=.000515,pad_offset_m=.004,episode_reset_passed=True)

def replay():
    source = HERE.parents[1] / "diagnostics/hanger_ppo_scratch_20261113/docking/TRACE_RICH.json"
    rows = json.loads(source.read_bytes())
    fields = ("tcp_to_grasp_dist pregrasp_alignment finger_center_to_grasp_dist finger_grasp_imbalance "
              "gripper_close_progress left_finger_contact_score right_finger_contact_score hanger_lift_height "
              "hanger_touching_table hook_distance upright_score plane_alignment is_grasped hook_contact "
              "inserted_geometry hanging_candidate gripper_touching_table success").split()
    groups = {k:[] for k in ("before_grasp", "held_table", "held_clear_over_3cm")}
    state = V12()
    total = 0
    delta = []
    for row in rows:
        info = {k:torch.tensor(row[k]) for k in fields}
        state._has_been_grasped = torch.tensor(row["has_been_grasped"])
        state._stable_hang_steps = torch.tensor(row["stable_hang_steps"])
        a = torch.tensor(row["actions"])
        reward = state.compute_dense_reward(None, a, info)
        assert torch.isfinite(reward).all() and torch.equal(reward/12.,state.compute_normalized_dense_reward(None,a,info))
        g,table = info["is_grasped"], info["hanger_touching_table"]
        for key, mask in (("before_grasp",~state._has_been_grasped & ~g),
                          ("held_table",g & table),
                          ("held_clear_over_3cm",g & ~table & (info["hanger_lift_height"] > .03))):
            groups[key].extend(reward[mask].tolist())
        near = ~g & (info["tcp_to_grasp_dist"] < .12) & (info["gripper_close_progress"] < .85)
        closed, opened = a.clone(), a.clone()
        closed[:,-1], opened[:,-1] = 1., -1.
        advantage = state.compute_dense_reward(None,closed,info) - state.compute_dense_reward(None,opened,info)
        delta.extend(advantage[near].tolist())
        total += len(a)
    assert delta and min(delta) >= 0 and max(delta) > 0
    return dict(source=str(source.relative_to(HERE.parents[1])),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                frames=total,episodes=len(rows[0]["actions"]), source_protocol="archived delta commands and logged contemporary geometry; raw poses for full V12 geometry replay unavailable",
                raw_by_state={k:{"frames":len(v),"mean":sum(v)/len(v) if v else None} for k,v in groups.items()},
                nearby_nonfully_closed_frames=len(delta), close_minus_open_mean=sum(delta)/len(delta))

if __name__ == "__main__":
    assert hashlib.sha256(REFERENCE.read_bytes()).hexdigest() == DIGEST
    core = HERE / "v12_reward_core.py"
    assert core.read_bytes() == export().encode("utf8")
    result = dict(source_sha256=DIGEST, core_sha256=hashlib.sha256(core.read_bytes()).hexdigest(),
                  adapter_sha256=hashlib.sha256((HERE/"hanger_reward.py").read_bytes()).hexdigest(),
                  fixture=fixture(), replay=replay(), passed=True)
    (HERE/"REPLAY.json").write_bytes((json.dumps(result,indent=2,allow_nan=False)+"\n").encode("utf8"))
    print(json.dumps(result))
