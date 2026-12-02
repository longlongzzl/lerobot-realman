"""Move only the upper support box to the physically red box predicted from the same RGB."""
import torch


def support_center_action(agent, obs, private, eligible):
    chosen_upper = torch.where(obs['state'][:,22]>.5)[0]
    selected = eligible[chosen_upper]
    assert selected.any()
    det = agent.feature_net.extractors['rgb_0'].roi_predictor
    raw = []
    audit = torch.zeros((len(eligible),4),device=eligible.device)

    def replace_center(module, args, returned):
        prediction = module.last_pred_bboxes_float
        confidence = module.last_vis
        if not raw:
            assert prediction.shape[0]==len(eligible)
            red_vis = confidence[chosen_upper,1]
            box = prediction[chosen_upper,1] / red_vis.clamp_min(.05)[:,None]
            raw.append(((box[:,:2]+box[:,2:])*.5,red_vis))
            return returned
        assert len(raw)==1 and prediction.shape[0]==len(chosen_upper)
        center,red_vis = raw[0]
        support_vis = confidence[:,2]
        use = selected & (red_vis>.55) & (support_vis>.55)
        box = prediction[:,2]/support_vis.clamp_min(.05)[:,None]
        old_center = (box[:,:2]+box[:,2:])*.5
        half = (box[:,2:]-box[:,:2])*.5
        bounds = box.new_tensor(args[0].shape[-2:])
        target = torch.minimum(torch.maximum(center,half),bounds-half)
        shift = torch.where(use[:,None],target-old_center,0)
        moved = box + torch.cat((shift,shift),dim=1)
        changed = prediction.clone()
        changed[:,2] = torch.where(use[:,None],moved*support_vis[:,None],prediction[:,2])
        # The same box serves the float named-box branch and the rounded image mask.
        module.last_pred_bboxes_float = changed
        updated = returned.clone()
        updated[:,2] = changed[:,2].round().long().clamp(min=0)
        audit[chosen_upper] = torch.stack((use,shift[:,0],shift[:,1],(target-center).norm(dim=1)),dim=1)
        raw.append(True)
        return updated

    hook = det.register_forward_hook(replace_center)
    try:
        action=agent.get_action(obs,private,deterministic=True,alpha=0.)
    finally:
        hook.remove()
    assert len(raw)==2
    return action,audit
