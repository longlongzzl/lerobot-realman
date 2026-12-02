from pathlib import Path
import hashlib
import json
import sys
import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image,ImageDraw,ImageFont

OUT=Path(__file__).resolve().parent


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def measure(data):
    grip=data['grasp']
    ext=data['extension']
    assert grip.shape==ext.shape==(120,32)
    opened=grip & (ext>=.06)
    distance_held=np.zeros_like(ext)
    lowest=ext[0].copy()
    for t in range(len(ext)):
        continuing=grip[t] & grip[t-1] if t>0 else np.zeros(32,dtype=bool)
        lowest=np.where(continuing,np.minimum(lowest,ext[t]),ext[t])
        distance_held[t]=np.where(grip[t],ext[t]-lowest,0.)
    grip_pull=(opened & (distance_held>=.03)).any(0)
    return dict(count=32,grasp=int(grip.any(0).sum()),held_and_opened_6cm=int(opened.any(0).sum()),
                held_for_3cm_pull_to_6cm=int(grip_pull.sum()),end_held_open=int(opened[-1].sum()),
                ever_open_regardless_of_grasp=int((ext>=.06).any(0).sum()),
                native_success_once=int(data['success'].any(0).sum()))


def render(folder,model,seed,lane,name,selection):
    pre=f'rollout_{model}_{seed}'
    caps=[cv2.VideoCapture(str(folder/f'{pre}_lane{lane}_{view}.mp4')) for view in ('side','sensor')]
    assert all(c.get(7)==61 and c.get(5)==10 for c in caps)
    with np.load(folder/(pre+'.npz')) as z:
        ext=np.r_[0,z['extension'][:,lane]]*100
        dist=np.r_[z['initial_dist'][lane],z['dist'][:,lane]]*100
        grasp=np.r_[False,z['grasp'][:,lane]]
        ticks=z['frame_ticks']
    title=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',24)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19)
    small=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',15)
    target=OUT/(name+'.mp4')
    with imageio.get_writer(target,fps=10,codec='libx264',macro_block_size=None,ffmpeg_params=['-threads','1']) as wr:
        for t in ticks:
            im=Image.new('RGB',(810,422),(22,27,32));d=ImageDraw.Draw(im)
            d.text((14,8),f'{model.upper()} · 第 {selection["selected_iteration"]} 号权重',font=title,fill='white')
            d.text((683,12),f'{t/20:.2f} 秒',font=font,fill='#f1dfa4')
            for c,(x,w,h,label) in zip(caps,((14,454,260,'侧视相机'),(488,298,260,'策略相机'))):
                ok,frame=c.read();assert ok
                rgb=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
                scale=min(w/rgb.width,h/rgb.height);rgb=rgb.resize((round(rgb.width*scale),round(rgb.height*scale)),Image.Resampling.LANCZOS)
                d.text((x,49),label,font=font,fill='white');im.paste(rgb,(x+(w-rgb.width)//2,82+(h-rgb.height)//2))
            state='夹住把手' if grasp[t] else '未夹住'
            d.text((14,351),f'双指抓持检测   {state}       抽屉开度   {ext[t]:.1f} cm       指垫中心距把手   {dist[t]:.1f} cm',font=font,fill='#f4f4f4')
            d.text((14,391),f'固定柜   ·   自然起点   ·   种子 {seed}，第 {lane+1} 局',font=small,fill='#bbd2d8')
            wr.append_data(np.asarray(im))
    for c in caps:c.release()
    cap=cv2.VideoCapture(str(target));assert cap.isOpened() and cap.get(7)==61 and cap.get(5)==10
    thumbs=[]
    for tick in (0,12,23,36,49,60):
        cap.set(1,tick);ok,im=cap.read();assert ok
        thumbs.append(cv2.resize(im,(405,211)))
    cap.release()
    thumb=np.vstack([np.hstack(thumbs[i:i+2]) for i in (0,2,4)])
    cv2.imencode('.jpg',thumb)[1].tofile(str(OUT.parents[1]/'tmp'/f'{name}_帧核验.jpg'))
    occ=np.flatnonzero(grasp)
    pull=np.flatnonzero(grasp & (ext>=6))
    return dict(seed=seed,lane_zero_based=lane,video=target.name,first_grasp_s=float(occ[0]/20) if len(occ) else None,
        first_held_open_s=float(pull[0]/20) if len(pull) else None,end_ext_cm=float(ext[-1]),max_ext_cm=float(ext.max()))


def review(folder,models):
    selection=json.loads((OUT/'selection.json').read_text())
    manifest=json.loads((folder/'SOURCE_MANIFEST.json').read_text())
    contract=json.loads((folder/'RUN_CONTRACT.json').read_text())
    assert contract['training_cap_per_arm']==0 and contract['horizon']==120
    receipts=[json.loads(line) for line in (folder/'health.jsonl').read_text().splitlines()]
    result={}
    for model in models:
        weight=selection[model]['sha256']
        assert weight==digest(OUT/model/'policy.pt')==manifest[f'{model}/policy.pt']==contract['weights'][model]
        summaries=[];metas=[]
        for seed in contract['seeds']:
            pre=f'rollout_{model}_{seed}'
            p=folder/(pre+'.npz')
            meta=json.loads((folder/(pre+'.json')).read_text())
            rec=[r for r in receipts if r['source']==p.name]
            assert len(rec)==1 and sha_equal(p,meta,rec[0]) and meta['checkpoint_sha256']==weight
            with np.load(p) as z:
                assert z['initial_dist'].min()>.05 and np.isfinite(z['action']).all()
                summary=measure(z)
            assert [summary[k] for k in ('grasp','held_and_opened_6cm','end_held_open')]==[meta[k] for k in ('grasp','pulled','end_pulled')]
            summaries.append(summary);metas.append(meta)
        total={key:sum(row[key] for row in summaries) for key in summaries[0]}
        opened=next((row for row in metas if row['video_lanes']['opened'] is not None),None)
        sample=opened or metas[0]
        lane=sample['video_lanes']['opened'] if opened else 0
        label=model.upper()+('_抓住拉开' if opened else '_自然起点')
        total['shown']=render(folder,model,sample['seed'],lane,label,selection[model])
        total['by_seed']=dict(zip(contract['seeds'],summaries));result[model]=total
    if len(models)==2:
        assert (folder/'COMPLETED.json').is_file() and sum(r['scene_transitions'] for r in receipts)==contract['evaluation_steps']
        (OUT/'results.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))


def sha_equal(p,meta,receipt):
    return digest(p)==meta['archive_sha256']==receipt['source_hash']


if __name__=='__main__':review(OUT/sys.argv[1],sys.argv[2:] or ['v3','v33'])
