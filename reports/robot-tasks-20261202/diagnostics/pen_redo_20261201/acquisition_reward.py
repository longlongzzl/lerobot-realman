"""First-pinch reward measurement with the same pose reference as the task evaluator."""
import math
import torch

class ContactReference:
    def __init__(self, pose, step):
        self.reference=pose.clone()
        self.previous=pose.clone()
        self.step=step.clone()
        self.contact_seen=torch.zeros_like(step,dtype=torch.bool)
        self.reference_valid=torch.zeros_like(self.contact_seen)
        self.free_seen=torch.zeros_like(self.contact_seen)
        self.held_seen=torch.zeros_like(self.contact_seen)
        self.early=torch.zeros_like(self.contact_seen)
        self.collision=torch.zeros_like(self.contact_seen)
        self.clean=torch.ones_like(self.contact_seen)

    def observe(self, step, pose, force, held, closed, dist, down, perp, collision):
        # Observation at reset (step 0) counts for contact and safety as in Quality.
        self.step=step.clone()
        before=~self.held_seen
        new_contact=(~self.contact_seen)&(force>=.05)
        self.reference=torch.where(new_contact[:,None],self.previous,self.reference)
        self.reference_valid |= new_contact & self.free_seen
        self.contact_seen |= new_contact
        free=(~self.contact_seen)&(force<.05)
        self.previous=torch.where(free[:,None],pose,self.previous)
        self.free_seen |= free
        self.early |= before & (closed>.75) & ((dist>.015)|(down<.95)|(perp<.90))
        self.collision |= before & collision
        take=before&held
        shift=(pose[:,:3]-self.reference[:,:3]).norm(dim=-1)
        # Compare the quaternion dot product at the angular boundary without acos.
        q=torch.nn.functional.normalize(pose[:,3:].double(),dim=-1)
        ref=torch.nn.functional.normalize(self.reference[:,3:].double(),dim=-1)
        within_angle=(q*ref).sum(-1).abs()>=math.cos(math.radians(5)/2)
        valid=self.reference_valid & (shift<=.001) & within_angle & (~self.early) & (~self.collision) & (down>=.95) & (perp>=.90)
        self.clean &= (~take) | valid
        self.held_seen |= take
        return self.clean

def measure(env,info):
    pressure=torch.stack([env.scene.get_pairwise_contact_forces(link,env.pen).norm(dim=-1) for link in env.agent.robot.links]).amax(0)
    floor=torch.stack([env.scene.get_pairwise_contact_forces(link,env.table_scene.table).norm(dim=-1) for link in (env.agent.finger1_link,env.agent.finger2_link)]).amax(0)
    return dict(step=env._elapsed_steps,pose=env.pen.pose.raw_pose,force=pressure,held=info['is_grasped'].bool(),
        closed=info['gripper_closed_fraction'],dist=info['grasp_target_dist'],down=info['approach_down_score'],
        perp=info['tcp_jaw_to_pen_perp_score'],collision=info['self_coll'].bool()|info['arm_touching_table'].bool()|(floor>=.01))
