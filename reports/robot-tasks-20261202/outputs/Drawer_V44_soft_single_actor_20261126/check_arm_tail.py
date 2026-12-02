"""Audit the robot base, arm, drive target and complete motion against the recorded commands."""
import hashlib
import json
import sys
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


SEEDS=(761101,761102)
MODES=('fixed_native','free_native','free_tracking','free_workspace')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(folder,extra=None,brake=None):
    assert (folder/'COMPLETED.json').is_file()
    receipt={r['source']:r for r in map(json.loads,(folder/'health.jsonl').read_text().splitlines())}
    assert len(receipt)==10
    contract=json.loads((folder/'RUN_CONTRACT.json').read_text())
    assert contract['weight']==sha(folder.parents[2]/'diagnostics/ckpt_901_success0.812_v44_drawer.pt')
    bounds=json.loads((folder/'arm_bounds.json').read_text())
    refs={};summary={};per_lane={}
    additional={k:v for k,v in [('free_envelope',extra),('free_endpull',brake)] if v is not None}
    modes=MODES+tuple(additional)
    for origin in additional.values():
        assert (origin/'COMPLETED.json').is_file() and sha(origin/'arm_bounds.json')==sha(folder/'arm_bounds.json')
        assert json.loads((origin/'RUN_CONTRACT.json').read_text())['weight']==contract['weight']
        receipt.update({r['source']:r for r in map(json.loads,(origin/'health.jsonl').read_text().splitlines()) if r['source'].endswith('.npz')})
    for mode in modes:
        bundles=[]
        for seed in SEEDS:
            path=additional.get(mode,folder)/f'arm_{mode}_{seed}.npz'
            assert receipt[path.name]['source_hash']==sha(path)
            with np.load(path) as z:
                r={k:z[k] for k in z.files}
            assert all(np.isfinite(v).all() for v in r.values())
            if mode.startswith('free'):
                np.testing.assert_allclose(r['start'],refs.setdefault(seed,r['start']),atol=2e-5,rtol=0)
            expected=r['initial_target'][None,:,:]+np.cumsum(.05*np.clip(r['action'][:,:,:7],-1,1),axis=0)
            np.testing.assert_allclose(expected,r['target'],atol=.0001,rtol=0)
            unchanged=(r['end_reason']==0) if mode=='free_endpull' else np.ones(r['gap'].shape,dtype=bool)
            np.testing.assert_array_equal(r['raw'][:,:,-1][unchanged],r['action'][:,:,-1][unchanged])
            bundles.append(r)
        data={k:np.concatenate([r[k] for r in bundles],axis=0 if k in ('home','start','initial_tcp','initial_target') else 1) for k in bundles[0]}
        q=data['q'];target=data['target'];home=data['home'][None,:,:];tcp=data['tcp']
        err=np.abs(q-home).max(2)
        tracking=np.abs(q-target).max(2)
        tcp_path=np.linalg.norm(np.diff(np.concatenate((data['initial_tcp'][None,:,:],tcp)),axis=0),axis=2)
        diff=target-home
        out=np.maximum(np.maximum(np.asarray(bounds['low'])-diff,diff-np.asarray(bounds['high'])),0).max(2)
        if mode in ('free_workspace','free_envelope'):assert out.max()<.0001
        med=lambda v:float(np.median(v))
        row=dict(n=64,grasp=int(data['ever_grasp'][-1].sum()),opened=int(data['opened'][-1].sum()),
                 released=int(data['released'][-1].sum()),home=int((data['home_hold'][-1]>=10).sum()),
                 moved=int(data['moved'][-1].sum()),base_motion_max_m=float(np.linalg.norm(data['robot_base'],axis=2).max()),
                 end_gap_median_mm=1000*med(data['gap'][-1]),end_handle_contact=int((data['force'][-1]>=.5).sum()),
                 end_legacy_success_at_120=int(data['legacy_success'][119].sum()),
                 any_terminal_at_120=int(data['terminated'][:120].any(0).sum()),
                 late_tcp_path_median_m=med(tcp_path[120:].sum(0)),last2s_tcp_path_median_m=med(tcp_path[-40:].sum(0)),
                 peak_tracking_error_median_rad=med(tracking.max(0)),max_arm_speed_median_rad_s=med(np.linalg.norm(data['qvel'],axis=2).max(0)),
                 any_physical_joint_over_2rad_from_home=int((err.max(0)>2).sum()),
                 samples={})
        crossed=err>2
        first=np.where(crossed.any(0),crossed.argmax(0)+1,241)
        moving=np.linalg.norm(data['qvel'],axis=2)>.25
        row.update(legacy_success_ever_in_native_horizon=int(data['legacy_success'][:120].any(0).sum()),
                   legacy_success_while_moving=int((moving[:120]&data['legacy_success'][:120]).any(0).sum()),
                   median_first_physical_2rad_s=med(first[crossed.any(0)])/20 if crossed.any() else None)
        if mode=='free_endpull':
            reason=data['end_reason'][-1];opening=reason==1
            released=(data['gap'][-1]>=.08)&(data['force'][-1]<.5)&~data['grasp'][-1]
            row.update(stopped_after_measured_open=int(opening.sum()),aborted_at_limit=int((reason==2).sum()),
                       stopped_open_gripper_no_handle_force=int((opening&released).sum()),
                       stopped_open_gripper_clear_6cm=int((opening&released&(data['handle_dist'][-1]>=.06)).sum()),
                       stopped_still_open_6cm=int((opening&(data['extension'][-1]>=.06)).sum()),
                       stopped_and_still_open_without_cabinet_disturbance=int((opening&released&(data['extension'][-1]>=.06)&~data['moved'][-1]).sum()),
                       last2s_tcp_path_p95_m=float(np.percentile(tcp_path[-40:].sum(0),95)))
        for t in (40,60,80,100,120,160,200,240):
            i=t-1
            row['samples'][str(t)]=dict(measured_max_home_error_median_rad=med(err[i]),
                commanded_max_home_error_median_rad=med(np.abs(diff[i]).max(1)),tracking_error_median_rad=med(tracking[i]),
                raw_max_arm_action_median=med(np.abs(data['raw'][i,:,:7]).max(1)),
                tcp_distance_to_start_median_m=med(np.linalg.norm(tcp[i]-data['initial_tcp'],axis=1)),
                measured_over_2rad=int((err[i]>2).sum()),command_outside_grasp_envelope=int((out[i]>.0001).sum()))
        if mode=='free_native':
            sets=folder.parent/'drawer_v44_soft_probe_20261126_r3'
            for seed,r in zip(SEEDS,bundles):
                with np.load(sets/f'free_before_base_current_delta_{seed}.npz') as old:
                    cc=old['columns'].tolist();prior=old['history']
                    np.testing.assert_array_equal(prior[-1,:,cc.index('grasp')].astype(bool),r['ever_grasp'][-1])
                    # The side camera is sampled more frequently in this replay; allow simulator roundoff.
                    row.setdefault('prior_median_end_home_rad',[]).append(med(prior[-1,:,cc.index('home_error')]))
        for metric in ('ever_grasp','opened','moved'):
            per_lane[mode,metric]=data[metric][-1].astype(bool)
        summary[mode]=row
    for mode in modes[2:]:
        row=summary[mode]
        for metric in ('ever_grasp','opened','moved'):
            before=per_lane['free_native',metric];after=per_lane[mode,metric]
            row[metric+'_paired_lost']=int((before&~after).sum())
            row[metric+'_paired_new']=int((~before&after).sum())
    result=dict(weight=contract['weight'],calibration=bounds,seed_list=SEEDS,
                nominal_steps=120,stress_steps=240,control_hz=20,conditions=summary)
    (folder/'arm_report.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    return result


def render(folder,extra=None,mode='free_workspace',brake=None):
    modes=('fixed_native','free_native',mode) if brake is None else ('free_native',mode,'free_endpull')
    labels=(('原固定柜 · 原 V44','5 kg 自由柜 · 原 V44','5 kg 自由柜 · 有界臂指令') if brake is None else
            ('自由柜 · 原 V44','自由柜 · 有界臂指令','自由柜 · 拉开后制动松爪'))
    clips=[];traces=[]
    for mode in modes:
        prefix=f'arm_{mode}_761101'
        src=extra if mode=='free_envelope' else (brake if mode=='free_endpull' else folder)
        cap=cv2.VideoCapture(str(src/(prefix+'.mp4')))
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==60 and cap.get(cv2.CAP_PROP_FPS)==5
        clips.append(cap)
        with np.load(src/(prefix+'.npz')) as z:
            traces.append((np.abs(z['q'][:,0]-z['home'][0]).max(1),np.abs(z['target'][:,0]-z['home'][0]).max(1),
                           z['gap'][:,0]*1000,z['extension'][:,0]*1000))
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18)
    body=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',16)
    name='V44_末段机械臂同起点对照.mp4' if brake is None else 'V44_原版与制动松爪_同起点.mp4'
    with imageio.get_writer(folder/name,fps=5,codec='libx264',macro_block_size=None) as w:
        for k in range(60):
            canvas=Image.new('RGB',(1008,370),(20,24,29));d=ImageDraw.Draw(canvas);i=k*4
            flag='原评估时段' if i<120 else '延长运行'
            d.text((12,5),f'{(i+1)/20:.2f} 秒   {flag}',font=font,fill='white')
            for j,(cap,label,(q,t,g,opening)) in enumerate(zip(clips,labels,traces)):
                ok,frame=cap.read();assert ok
                x=j*336;d.text((x+8,38),label,font=body,fill='white')
                im=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)).resize((328,234),Image.Resampling.LANCZOS)
                canvas.paste(im,(x+4,65))
                d.text((x+8,306),f'偏离初始姿态  实际 {q[i]:.2f} / 目标 {t[i]:.2f} rad',font=body,fill='white')
                d.text((x+8,336),f'夹爪间距 {g[i]:.0f} mm   抽屉开度 {opening[i]:.0f} mm',font=body,fill='white')
            w.append_data(np.asarray(canvas))
    for cap in clips:cap.release()


if __name__=='__main__':
    folder=Path(sys.argv[1]).resolve()
    extra=Path(sys.argv[2]).resolve() if len(sys.argv)>2 else None
    brake=Path(sys.argv[3]).resolve() if len(sys.argv)>3 else None
    report=summarize(folder,extra,brake)
    for name,row in report['conditions'].items():
        print(name,{k:row[k] for k in ('grasp','opened','moved','released','home','end_handle_contact','late_tcp_path_median_m')},row['samples']['240'])
    candidates=[k for k in report['conditions'] if k in ('free_workspace','free_envelope')]
    selected=min(candidates,key=lambda k:(
        report['conditions'][k]['any_physical_joint_over_2rad_from_home'],
        report['conditions'][k]['opened_paired_lost'],
        report['conditions'][k]['ever_grasp_paired_lost'],
        report['conditions'][k]['late_tcp_path_median_m']))
    report['video_candidate']=selected
    (folder/'arm_report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    render(folder,extra,selected)
    if brake is not None:render(folder,extra,selected,brake)
