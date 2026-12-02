"""Check pitch, contact partners and timing against the previously shown frozen rollout."""
from pathlib import Path
import hashlib
import json
import sys
import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image,ImageDraw,ImageFont

OUT=Path(__file__).resolve().parent
BASE=OUT/'drawer_historical_v3_v33_best_20261127_r1'
SEEDS=(761101,761102)
LIMIT=.05


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def read_case(folder,variant,seed):
    prefix=f'rollout_v3_{variant}_{seed}'
    with np.load(folder/(prefix+'_contacts.npz')) as z:
        labels=z['labels'];hz=int(z['physics_hz']);assert hz==100
        forces=z['force_n'];angles=z['angles'];assert forces.shape==(120,5,32,len(labels))
    meta=json.loads((folder/(prefix+'.json')).read_text())
    path=folder/(prefix+'.npz')
    assert sha(path)==meta['archive_sha256']
    assert meta['checkpoint_sha256']==json.loads((OUT/'selection.json').read_text())['v3']['sha256']
    with np.load(path) as z,np.load(BASE/f'rollout_v3_{seed}.npz') as ref:
        for k in ('initial_q','initial_root','initial_handle'):np.testing.assert_allclose(z[k],ref[k],atol=1e-6,rtol=0)
        differences={k:float(np.abs(z[k]-ref[k]).max()) for k in ('q','extension','action','tcp')}
        g=z['grasp'];ext=z['extension']
    part,robot,target=labels.T
    finger=np.isin(part,['手指连杆','指端'])
    body=np.isin(target,['上抽屉','下抽屉','柜框'])
    post=np.isin(target,['左支柱','右支柱'])
    assert post.any()==(variant=='posts')
    masks=dict(finger_drawer=finger & body, finger_upper=finger & (target=='上抽屉'),
        finger_lower=finger & (target=='下抽屉'),finger_frame=finger & (target=='柜框'),
        palm_drawer=(part=='手掌')&(target!='桌面'),arm_drawer=(part=='机械臂')&(target!='桌面'),
        table=(target=='桌面'),finger_posts=finger & post,tip_handle=(part=='指端')&(target=='横杆'))
    masks['off_handle'] = masks['finger_drawer'] | masks['palm_drawer'] | masks['arm_drawer'] | masks['table']
    masks['off_crossbar']=masks['off_handle'] | masks['finger_posts']
    off_idx=np.flatnonzero(masks['off_handle'])
    peak=forces.max(1)
    cats={k:(peak[:,:,mask].max(2) if mask.any() else np.zeros(g.shape)) for k,mask in masks.items()}
    # First substep of off-handle contact, and its exact named collision pair.
    above=forces[:,:,:,off_idx].max(3)>=LIMIT
    hit=above.reshape(600,32);first=hit.argmax(0)
    first_sec=np.where(hit.any(0),(first+1)/hz,np.nan)
    pair=off_idx[forces[first//5,first%5,np.arange(32)][:,off_idx].argmax(1)]
    first_names=[' / '.join(labels[j]) if hit[:,i].any() else None for i,j in enumerate(pair)]
    return dict(grasp=g,ext=ext,angles=angles,cats=cats,diffs=differences,labels=labels,
                first_sec=first_sec,first_names=first_names)


def first_sec(mask,hz=20):
    ids=np.flatnonzero(mask)
    return float((ids[0]+1)/hz) if ids.size else None


def summarize(cases):
    g=np.concatenate([c['grasp'] for c in cases],axis=1)
    ext=np.concatenate([c['ext'] for c in cases],axis=1)
    angles=np.concatenate([c['angles'] for c in cases],axis=1)
    cats={k:np.concatenate([c['cats'][k] for c in cases],1) for k in cases[0]['cats']}
    success=g & (ext>=.06)
    good=success.any(0)
    in_grasp=g.any(0)
    first_grasp=g.argmax(0);first_open=success.argmax(0)
    times=np.arange(len(g))[:,None]
    summary=dict(episodes=g.shape[1],grasp=int(in_grasp.sum()),opened=int(good.sum()),
        contact_measure='maximum pair force averaged over a single 0.01 s physics step',force_threshold_n=LIMIT,
        first_grasp_tilt_median_deg=float(np.median(angles[first_grasp,np.arange(g.shape[1]),0][in_grasp])) if in_grasp.any() else None,
        first_grasp_jaw_bar_median_deg=float(np.median(angles[first_grasp,np.arange(g.shape[1]),1][in_grasp])) if in_grasp.any() else None,
        groups={})
    for name,values in cats.items():
        contact=values>=LIMIT
        up_to=(contact & (times<=first_open)).any(0)
        pre=(contact & (times<first_grasp)).any(0)
        summary['groups'][name]=dict(ever=int(contact.any(0).sum()),on_opened_episodes=int((contact.any(0)&good).sum()),
            by_first_open=int((up_to&good).sum()),before_first_grasp=int((pre&in_grasp).sum()),
            during_grasp=int((contact&g).any(0).sum()),ever_at_least_1n=int((values>=1.).any(0).sum()),
            episode_peak_median_n=float(np.median(values.max(0))),abs_peak_n=float(values.max()))
    summary['opened_without_offhandle_through_open']=int(good.sum())-summary['groups']['off_handle']['by_first_open']
    summary['opened_without_offcrossbar_through_open']=int(good.sum())-summary['groups']['off_crossbar']['by_first_open']
    return summary


def example(case):
    i=1
    g=case['grasp'][:,i];ext=case['ext'][:,i];angles=case['angles'][:,i]
    hits=np.flatnonzero(g);idx=hits[0] if hits.size else None
    return dict(first_grasp_s=first_sec(g),first_open_s=first_sec(g&(ext>=.06)),
        tilt_at_grasp_deg=float(angles[idx,0]) if idx is not None else None,
        jaw_to_bar_at_grasp_deg=float(angles[idx,1]) if idx is not None else None,
        first_offhandle_s=(float(case['first_sec'][i]) if np.isfinite(case['first_sec'][i]) else None),
        first_offhandle_pair=case['first_names'][i],
        peak_n={k:float(a[:,i].max()) for k,a in case['cats'].items()},
        first_posts_s=first_sec(case['cats']['finger_posts'][:,i]>=LIMIT),
        first_upper_s=first_sec(case['cats']['finger_upper'][:,i]>=LIMIT))


def render(folder,cases):
    variants=('native','posts')
    cap=[cv2.VideoCapture(str(folder/f'rollout_v3_{v}_761101_lane1_side.mp4')) for v in variants]
    assert all(c.get(7)==61 and c.get(5)==10 for c in cap)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19)
    small=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',16)
    name=OUT/'V3_歪抓与碰撞复核.mp4'
    with imageio.get_writer(name,fps=10,codec='libx264',macro_block_size=None,ffmpeg_params=['-threads','1']) as wr:
        for k in range(61):
            img=Image.new('RGB',(824,416),(20,25,31));d=ImageDraw.Draw(img)
            d.text((12,5),f'V3  ·  同一自然起点     {k/10:.2f} 秒',font=font,fill='white')
            for j,(variant,camera) in enumerate(zip(variants,cap)):
                c=cases[variant][0];x=j*412+8
                ok,f=camera.read();assert ok
                d.text((x,39),('原横杆碰撞体','横杆加两根支柱碰撞体')[j],font=font,fill='white')
                src=Image.fromarray(cv2.cvtColor(f,cv2.COLOR_BGR2RGB)).resize((336,235),Image.Resampling.LANCZOS)
                img.paste(src,(x+32,72))
                t=k*2-1;lane=1
                if k:
                    g=c['grasp'][t,lane];ext=100*c['ext'][t,lane]
                    label=(('手指碰柜框','finger_frame'),('碰上抽屉','finger_upper'),('碰下抽屉','finger_lower'),
                           ('手掌接触','palm_drawer'),('机械臂接触','arm_drawer'),('碰桌面','table'),
                           ('手指碰支柱','finger_posts'))
                    hits=[a for a,b in label if c['cats'][b][max(0,t-1):t+1,lane].max()>=LIMIT]
                    angle=c['angles'][t,lane,0]
                    d.text((x+4,317),f'{"夹住" if g else "未夹住"}    开度 {ext:.1f} cm    夹爪偏离竖直 {angle:.0f}°',font=small,fill='white')
                    d.text((x+4,351),'、'.join(hits) or '未检出横杆以外接触',font=small,fill='#ffcd95' if hits else '#bfd4dc')
            d.text((12,390),'接触提示显示过去 0.1 秒内达到 0.05 N 的接触。',font=small,fill='#bbc8cf')
            wr.append_data(np.asarray(img))
    for c in cap:c.release()
    c=cv2.VideoCapture(str(name));assert c.get(7)==61 and c.get(5)==10
    frames=[]
    for k in [15,25,40]:
        c.set(1,k);ok,f=c.read();assert ok;frames.append(cv2.resize(f,(578,291)))
    cv2.imencode('.jpg',np.vstack(frames))[1].tofile(str(OUT.parents[1]/'tmp/V3_contact_audit_preview.jpg'))
    c.release()


if __name__=='__main__':
    folder=OUT/sys.argv[1];models=sys.argv[2:] or ['native','posts']
    cases={v:[read_case(folder,v,s) for s in SEEDS] for v in models}
    result={v:dict(overall=summarize(c),shown=example(c[0]),trajectory_delta=[s['diffs'] for s in c]) for v,c in cases.items()}
    print(json.dumps(result,ensure_ascii=False,indent=1))
    if len(models)==2:
        assert (folder/'COMPLETED.json').exists()
        (OUT/'V3_contact_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
        render(folder,cases)
