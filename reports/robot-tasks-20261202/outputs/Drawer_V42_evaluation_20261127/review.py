"""Audit the frozen V42 and V44 runs and render the preselected lane from each."""
from pathlib import Path
import hashlib
import json
import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent / 'Drawer_V44_soft_single_actor_20261126'
FOLDERS = {'V42': RUNS/'drawer_v44_soft_compare_v42_20261127_r1',
           'V44': RUNS/'drawer_v44_soft_arm_motion_20261127_r1'}
SEEDS = (761101, 761102)
SCENES = ('fixed', 'free')


def stem(model, scene, seed):
    prefix = 'arm_v42' if model == 'V42' else 'arm'
    return f'{prefix}_{scene}_native_{seed}'


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def summarize(data, horizon):
    q = data['q'][:horizon]
    errors = np.abs(q-data['home'][None]).max(axis=2)
    opened = data['opened'][:horizon]
    released = data['released'][:horizon]
    held = data['home_hold'][:horizon] >= 10
    # At step t the actor has only observed opening events through t-1.
    post_open = np.zeros_like(opened)
    post_open[1:] = opened[:-1]
    cmd = data['action'][:horizon,:,-1]
    steps = np.linalg.norm(np.diff(data['tcp'][:horizon], axis=0, prepend=data['initial_tcp'][None]), axis=2)
    arm_over = errors[-1] > 2
    return dict(episodes=q.shape[1], grasp=int(data['ever_grasp'][horizon-1].sum()),
                opened_after_grasp=int(opened[-1].sum()),
                physical_release_and_clear=int(released[-1].sum()),
                opened_then_still_grasping_at_end=int((opened[-1] & data['grasp'][horizon-1]).sum()),
                episodes_with_post_open_action=int(post_open.any(0).sum()),
                episodes_commanding_open_after_opening=int((post_open & (cmd < -.05)).any(0).sum()),
                fraction_post_open_ticks_commanding_close=float(np.mean(cmd[post_open] > .05)) if post_open.any() else None,
                end_still_open=int((data['extension'][horizon-1] >= .06).sum()),
                home_ever=int(held.any(0).sum()), home_at_end=int(held[-1].sum()),
                released_then_all_joints_within_015rad=int((released & (errors<=.15)).any(0).sum()),
                cabinet_moved=int(data['moved'][horizon-1].sum()),
                end_joint_max_error_median_rad=float(np.median(errors[-1])),
                any_joint_over_2rad_during_window=int((errors>2).any(0).sum()),
                end_joint_over_2rad=int(arm_over.sum()),
                tcp_path_last_6s_p95_m=float(np.percentile(steps[-120:].sum(0),95)),
                tcp_path_last_6s_median_m=float(np.median(steps[-120:].sum(0))),
                end_gap_median_mm=float(np.median(data['gap'][horizon-1])*1000))


def review():
    report, lane, starts = {}, {}, {}
    for model, folder in FOLDERS.items():
        assert (folder/'COMPLETED.json').is_file()
        journals = {r['source']:r['source_hash'] for r in map(json.loads,(folder/'health.jsonl').read_text().splitlines())}
        contract = json.loads((folder/'RUN_CONTRACT.json').read_text())
        weight = OUT/'v42_final.pt' if model=='V42' else OUT.parents[1]/'diagnostics/ckpt_901_success0.812_v44_drawer.pt'
        assert digest(weight)==contract['weight'] and contract['training_cap_per_arm']==0
        report[model] = {'sha256':digest(weight)}
        for scene in SCENES:
            bundles = []
            for seed in SEEDS:
                p = folder/(stem(model,scene,seed)+'.npz')
                assert digest(p)==journals[p.name]
                with np.load(p) as archive:
                    data={k:archive[k] for k in archive.files}
                assert data['q'].shape==(240,32,7)
                assert all(np.isfinite(a).all() for a in data.values())
                np.testing.assert_array_equal(data['raw'],data['action'])
                predicted = data['initial_target'][None]+np.cumsum(.05*np.clip(data['raw'][:,:,:7],-1,1),axis=0)
                np.testing.assert_allclose(data['target'],predicted,rtol=0,atol=.0001)
                for k in ('start','home','initial_target','initial_tcp'):
                    np.testing.assert_allclose(data[k],starts.setdefault((scene,seed,k),data[k]),rtol=0,atol=2e-5)
                if seed==SEEDS[0]:
                    lane[model,scene] = {k:data[k][:,0] for k in ('q','gap','extension','grasp','released','home_hold','tcp')}
                    lane[model,scene]['error'] = np.abs(data['q'][:,0]-data['home'][0]).max(1)
                bundles.append(data)
            d={k:np.concatenate([a[k] for a in bundles],axis=0 if k in ('start','home','initial_target','initial_tcp') else 1)
               for k in bundles[0]}
            report[model][scene] = {str(h):summarize(d,h) for h in (120,240)}
    return report,lane


def render(lane):
    title_font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',23)
    font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18)
    small = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',16)
    caps = {(model,scene):cv2.VideoCapture(str(folder/(stem(model,scene,SEEDS[0])+'.mp4')))
            for model,folder in FOLDERS.items() for scene in SCENES}
    assert all(cap.isOpened() and cap.get(5)==5 and cap.get(7)==60 for cap in caps.values())
    video = OUT/'V42_V44_同起点.mp4'
    with imageio.get_writer(video,fps=5,codec='libx264',macro_block_size=None,ffmpeg_params=['-threads','1']) as writer:
        for frame in range(60):
            i=frame*4
            img=Image.new('RGB',(784,694),(22,27,32))
            draw=ImageDraw.Draw(img)
            flag='原评估时段' if i<120 else '延长观察'
            draw.text((16,7),f'{(i+1)/20:.2f} 秒  /  {flag}',font=font,fill='#fff2bc')
            for col,model in enumerate(('V42','V44')):
                x=10+col*388
                draw.text((x+8,39),f'{model}  原始策略',font=title_font,fill='white')
                for row,scene in enumerate(SCENES):
                    y=78+306*row
                    cap=caps[model,scene];ok,f=cap.read();assert ok
                    rgb=Image.fromarray(cv2.cvtColor(f,cv2.COLOR_BGR2RGB)).resize((346,248),Image.Resampling.LANCZOS)
                    img.paste(rgb,(x+14,y))
                    draw.rectangle((x+14,y,x+126,y+26),fill='#24333e')
                    draw.text((x+19,y+2),'固定柜' if scene=='fixed' else '5 kg 自由柜',font=small,fill='white')
                    d=lane[model,scene]
                    draw.text((x+16,y+252),f'抽屉开度 {d["extension"][i]*100:.1f} cm     指间距 {d["gap"][i]*1000:.0f} mm',font=small,fill='white')
                    draw.text((x+16,y+275),f'距初始姿态最远关节  {d["error"][i]:.2f} rad',font=small,fill='#d5e7ec')
            writer.append_data(np.asarray(img))
    for cap in caps.values():cap.release()
    cap=cv2.VideoCapture(str(video))
    assert cap.get(7)==60 and cap.get(5)==5
    for frame in (0,29,59):
        cap.set(cv2.CAP_PROP_POS_FRAMES,frame);ok,f=cap.read();assert ok and f.shape[:2]==(694,784)
    cap.release()


if __name__=='__main__':
    scores,lane=review()
    render(lane)
    result=dict(control_hz=20,seeds=SEEDS,lanes_per_seed=32,video_seed=SEEDS[0],video_lane=0,
                common_environment='V44 evaluation setup',original_horizon=120,extended_horizon=240,
                paired_physical_starts_atol=2e-5,models=scores)
    (OUT/'evaluation.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(scores,indent=2))
