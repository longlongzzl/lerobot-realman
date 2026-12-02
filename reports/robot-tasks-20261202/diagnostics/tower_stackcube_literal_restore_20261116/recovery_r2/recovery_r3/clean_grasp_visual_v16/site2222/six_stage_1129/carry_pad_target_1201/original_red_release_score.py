"""Apply the original RM75 StackCube ready-to-open score to the lower pair."""
import torch

def original_red_release_score(pair, current_score, info):
    goal=pair._compute_stack_target_pos()
    distance=(goal-pair.cube_a.pose.p).norm(dim=-1)
    # On release_ready, horizontal distance is <2 cm, so the Stack transport offset is zero.
    place=1.-torch.tanh(5.*distance)
    opening=pair._compute_gripper_open_reward()
    ready_score=4.+place+opening
    return torch.where(info['release_ready'],ready_score,current_score)
