"""Read-only per-episode physical grasp/lift measures; no actor inputs."""
import torch
from lift_geometry import bottom_clearance

class Quality:
    def __init__(self,n,device):
        self.n=n
        self.grasp_run=torch.zeros(n,2,dtype=torch.long,device=device)
        self.lift_run=torch.zeros_like(self.grasp_run)
        self.grasp_ever=torch.zeros(n,2,dtype=torch.bool,device=device)
        self.lift_ever=torch.zeros_like(self.grasp_ever)
        self.held_1cm_ever=torch.zeros_like(self.grasp_ever)
        self.max_held_clearance=torch.zeros(n,2,device=device)
        self.end_held4cm=torch.zeros_like(self.grasp_ever)
        self.carry_ticks=torch.zeros(n,dtype=torch.long,device=device)
        self.first_xy=torch.zeros(n,device=device)
        self.last_xy=torch.zeros_like(self.first_xy)
        self.best_xy=torch.full_like(self.first_xy,float('inf'))
        self.place_run=torch.zeros(n,2,dtype=torch.long,device=device)
        self.place_ever=torch.zeros(n,2,dtype=torch.bool,device=device)
        self.topple_seen=torch.zeros(n,dtype=torch.bool,device=device)
        self.pose_ready_ever=torch.zeros_like(self.place_ever)
        self.place_end=torch.zeros_like(self.place_ever)
        self.support_force_seen=torch.zeros_like(self.place_ever)

    @torch.no_grad()
    def observe(self,u,active):
        grasp=torch.stack([u.agent.is_grasping(a) for a in [u.physical_a,u.cube_c]],-1).bool()
        clear=torch.stack([bottom_clearance(u.physical_a.pose,.02),bottom_clearance(u.cube_c.pose,.015)],-1)
        table=u._compute_contact_mask(u.gripper_links,u.table_scene.table).bool()
        pair=grasp & ~table[:,None]
        lift=pair & (clear>.04)
        mask=active[:,None]
        self.grasp_run=torch.where(mask,torch.where(pair,self.grasp_run+1,0),self.grasp_run)
        self.lift_run=torch.where(mask,torch.where(lift,self.lift_run+1,0),self.lift_run)
        self.grasp_ever|=mask & (self.grasp_run>=3)
        self.lift_ever|=mask & (self.lift_run>=10)
        self.held_1cm_ever|=mask & pair & (clear>.01)
        self.max_held_clearance=torch.maximum(self.max_held_clearance,torch.where(mask & pair,clear,torch.zeros_like(clear)))
        self.end_held4cm=torch.where(mask,lift,self.end_held4cm)
        carrying=active & pair[:,0] & (clear[:,0]>.01)
        xy=(u.physical_a.pose.p[:,:2]-u.physical_b.pose.p[:,:2]).norm(dim=-1)
        self.first_xy=torch.where(carrying & (self.carry_ticks==0),xy,self.first_xy)
        self.last_xy=torch.where(carrying,xy,self.last_xy)
        self.best_xy=torch.where(carrying,torch.minimum(self.best_xy,xy),self.best_xy)
        self.carry_ticks+=carrying.long()
        info=u.evaluate()
        placed=torch.stack([info['phase_current'],info['good_current']],-1).bool()
        ready=torch.stack([info['ab_current'] & grasp[:,0],info['phase_current'] & info['ca_current'] & grasp[:,1]],-1)
        self.place_run=torch.where(mask,torch.where(placed,self.place_run+1,0),self.place_run)
        self.place_ever|=mask & (self.place_run>=10)
        self.topple_seen |= active & self.place_ever[:,0] & u._stack_pairs.last_pair_rewards['red_toppled']
        self.pose_ready_ever|=mask & ready
        self.place_end=torch.where(mask,placed,self.place_end)
        force=torch.stack([u.scene.get_pairwise_contact_forces(u.physical_a,u.physical_b).norm(dim=-1),u.scene.get_pairwise_contact_forces(u.cube_c,u.physical_a).norm(dim=-1)],-1)
        self.support_force_seen|=mask & (force>.05) & placed

    def result(self):
        return dict(clean_carry_xy=dict(held_above_1cm_twice=int((self.carry_ticks>=2).sum()),ended_at_least_20mm_closer=int(((self.carry_ticks>=2) & (self.first_xy-self.last_xy>=.02)).sum()),ever_within_20mm=int((self.best_xy<.02).sum())),placement_counts=dict(red_toppled_after_stable10=int(self.topple_seen.sum()),ab_pose_ready_ever=int(self.pose_ready_ever[:,0].sum()),ca_pose_ready_ever=int(self.pose_ready_ever[:,1].sum()),ab_released_stable10=int(self.place_ever[:,0].sum()),both_released_good10=int(self.place_ever[:,1].sum()),ab_released_stable_end=int(self.place_end[:,0].sum()),both_released_good_end=int(self.place_end[:,1].sum()),ab_support_force_seen=int(self.support_force_seen[:,0].sum()),ca_support_force_seen=int(self.support_force_seen[:,1].sum())),placement10_flags=self.place_ever.cpu().tolist(),placement_end_flags=self.place_end.cpu().tolist(),definition='native bilateral force grasp3consecutive ticks; actual lowest corner>4cm with grasp and no gripper-table contact10consecutive ticks; end held separately',
            grasp3_flags=self.grasp_ever.cpu().tolist(),stable_lift4cm10_flags=self.lift_ever.cpu().tolist(),held1cm_ever_flags=self.held_1cm_ever.cpu().tolist(),end_held4cm_flags=self.end_held4cm.cpu().tolist(),max_held_bottom_clearance_m=self.max_held_clearance.cpu().tolist(),
            grasp3_counts=self.grasp_ever.sum(0).cpu().tolist(),stable_lift4cm10_counts=self.lift_ever.sum(0).cpu().tolist(),end_held4cm_counts=self.end_held4cm.sum(0).cpu().tolist(),objects=['A','C'])
