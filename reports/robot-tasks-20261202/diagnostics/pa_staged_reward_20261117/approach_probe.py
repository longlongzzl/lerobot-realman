import hashlib
import json
import numpy as np
import torch
from pa_grasp_training import classify_rollout
from pa_grasp_attempts import summarize

def array(x):
    return x.detach().cpu().numpy().copy()

def center(e):
    return (e.agent.finger1_pad.pose.p + e.agent.finger2_pad.pose.p) * .5

def nearby_mask(mask, region):
    candidates = []
    scores = []
    for dy, dx in ((0,8),(0,-8),(8,0),(-8,0),(0,16),(0,-16),(16,0),(-16,0)):
        other = torch.roll(mask,(dy,dx),(1,2))
        if dy>0: other[:,:dy]=False
        if dy<0: other[:,dy:]=False
        if dx>0: other[:,:,:dx]=False
        if dx<0: other[:,:,dx:]=False
        overlap=(other & mask).sum((1,2))
        score=(other & region).sum((1,2))-3*overlap
        candidates.append(other)
        scores.append(score)
    idx=torch.stack(scores).argmax(0)
    return torch.stack(candidates)[idx,torch.arange(len(mask),device=mask.device)]

def run(root,env,agent,sample,reset,step,budget,save,source_digest,physical_frames,*args):
    enc=agent.feature_net.extractors['rgb_0']
    cache={}
    original=env._append_visual_info
    def append(obs,info):
        result=original(obs,info)
        if 'roi_bbox_0_object' in result:
            seg=next(iter(obs['sensor_data'].values()))['segmentation'][...,0]
            ids=env._segmentation_ids_by_roi['object'].to(seg.device)
            cache['mask']=(seg[...,None]==ids[:,None,None,:]).any(-1) if ids.shape[0]==len(seg) else torch.isin(seg,ids.reshape(-1))
        return result
    def boxes(module,inputs,pred):
        if cache.get('fixed') is not None:return cache['fixed']
        selected=pred.clone()
        selected[:,1]=torch.where(cache['mask'].any((1,2))[:,None],cache['truth'],pred[:,1])
        return selected
    env._append_visual_info=append
    hook=enc.roi_predictor.register_forward_hook(boxes)
    agent.eval()
    previous=root.parent/'pa_cp3062_roi_diagnostic_22_20261126_r2/artifacts'
    expected=json.loads((previous/'ROI_RESULT.json').read_text())['modes']['true_box']
    rows=[]
    probes=[]
    try:
        obs,info=reset(300104,True,'eval_approach')
        assert hashlib.sha256(array(obs['rgb_0']).tobytes()).hexdigest()==expected['initial']['rgb_sha256']
        for t in range(320):
            cache['truth']=info['roi_bbox_0_object'].round().long()
            cache['fixed']=None
            a=sample(obs,info,True)[0].clone()
            if t%8==0:
                cache['fixed']=enc.last_pred_bboxes.clone()
                target=cache['mask']
                neighbor=nearby_mask(target, enc.last_context_roi_mask[:,0]>0)
                sample_row={'tick':t,'visible':array(target.sum((1,2))), 'control_overlap':array((target&neighbor).sum((1,2)))}
                for key,mask in [('object',target),('neighbor',neighbor)]:
                    rgb=obs['rgb_0'].clone()
                    rgb[mask]=128
                    changed=sample(dict(obs,rgb_0=rgb),info,True)[0]
                    sample_row[key]=array((changed[:,:7]-a[:,:7]).norm(dim=1))
                    sample_row[key+'_rgb']=array((rgb.float()-obs['rgb_0'].float()).abs().sum((1,2,3)))
                repeat=sample(obs,info,True)[0]
                assert torch.allclose(a,repeat,atol=1e-6,rtol=0)
                probes.append(sample_row)
            arm=env.agent.controller.controllers['arm']
            q=env.agent.robot.get_qpos()[:,:7].clone()
            goal=env._get_object_grasp_point()
            pos=center(env)
            offset=goal-pos
            old=arm._target_qpos.clone()
            record=dict(action=array(a),offset=array(offset),distance=array(info['finger_center_distance'].reshape(-1)),
                        position=array(pos),q=array(q),goal=array(goal))
            obs,_,_,_,info=step(a,'evaluation')
            record.update(dxyz=array(center(env)-pos),dq=array(env.agent.robot.get_qpos()[:,:7]-q),
                          limit=array(((old+.04*a[:,:7]-q).abs()>=.1).float()),target_step=array(arm._target_qpos-old))
            rows.append(record)
            if t%80==79:print('APPROACH',t+1,flush=True)
        lanes,_=classify_rollout(physical_frames)
        for i,l in enumerate(lanes):
            assert all(expected['lanes'][i][k]==v for k,v in l.items()),i
        R={k:np.stack([x[k] for x in rows]) for k in rows[0]}
        P={k:np.stack([x[k] for x in probes]) for k in probes[0]}
        distance_error=np.abs(np.linalg.norm(R['offset'],axis=2)-R['distance']).max()
        result=[]
        for i,l in enumerate(lanes):
            window={}
            for start,end in [(0,24),(24,80),(80,160),(160,320)]:
                sl=slice(start,end)
                f=(P['tick']>=start)&(P['tick']<end)&(P['visible'][:,i]>0)
                offset=R['offset'][sl,i]
                window[str(start)]=dict(
                    d_start=float(R['distance'][start,i]),d_end=float(R['distance'][end-1,i]),
                    offset_cm=np.median(offset*100,axis=0).tolist(),
                    arm_command=float(np.linalg.norm(R['action'][sl,i,:7],axis=1).mean()),
                    arm_step_rad=float(np.linalg.norm(R['dq'][sl,i],axis=1).mean()),
                    tip_step_mm=float(np.linalg.norm(R['dxyz'][sl,i],axis=1).mean()*1000),
                    towards_mm=float(((R['dxyz'][sl,i]*offset).sum(1)/np.maximum(np.linalg.norm(offset,axis=1),1e-7)).mean()*1000),
                    limit_frac=R['limit'][sl,i].mean(0).tolist(),
                    obj_response=float(P['object'][f,i].mean()) if f.any() else None,
                    neighbor_response=float(P['neighbor'][f,i].mean()) if f.any() else None,
                    control_overlap=float((P['control_overlap'][f,i]/P['visible'][f,i]).mean()) if f.any() else None)
            result.append(dict(tile=i+1,lift=bool(l['ever_lift']),attempt=l['attempts'][0]['start_tick'] if l['attempts'] else None,window=window))
        np.savez_compressed(root/'artifacts/APPROACH_TRACE.npz',**R,**{'probe_'+k:v for k,v in P.items()})
        save('APPROACH_RESULT.json',dict(lanes=result,model_digest=source_digest,matched_all_events=True,
             distance_check_m=float(distance_error),budget=budget.read()))
    finally:
        hook.remove()
        env._append_visual_info=original

