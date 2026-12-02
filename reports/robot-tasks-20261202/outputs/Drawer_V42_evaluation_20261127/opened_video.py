"""Make the replay of the first retained 6 cm opening in the first free-cabinet batch."""
import json
import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from review import OUT, RUNS, FOLDERS, SEEDS, digest, stem

folder=RUNS/'drawer_v44_soft_v42_opened_replay_20261127_r1'
record='arm_v42_free_replay4_761101'
lane=4


def main():
    assert (folder/'COMPLETED.json').is_file()
    contract=json.loads((folder/'RUN_CONTRACT.json').read_text())
    assert contract['weight']==digest(OUT/'v42_final.pt') and contract['recorded_lane']==lane
    receipts=[json.loads(row) for row in (folder/'health.jsonl').read_text().splitlines()]
    assert sum(r['scene_transitions'] for r in receipts)==contract['evaluation_steps']==7680
    assert all(r['source_hash']==digest(folder/(record+'.npz')) for r in receipts)
    original=FOLDERS['V42']/(stem('V42','free',SEEDS[0])+'.npz')
    with np.load(original) as ref,np.load(folder/(record+'.npz')) as replay:
        expected=ref['opened'][119] & ref['grasp'][119] & ref['grasp'][-1]
        expected &= (ref['extension'][119]>=.06)&(ref['extension'][-1]>=.06)
        assert np.flatnonzero(expected)[0]==lane
        np.testing.assert_allclose(ref['start'],replay['start'],atol=2e-5,rtol=0)
        assert replay['opened'][119,lane] and replay['grasp'][119,lane] and replay['grasp'][-1,lane]
        assert not replay['released'][:,lane].any()
        comparison={k:float(np.max(np.abs(ref[k][:,lane]-replay[k][:,lane]))) for k in ('q','tcp','gap','extension')}
        d={k:replay[k][:,lane].copy() for k in ('grasp','opened','gap','extension','raw','q','cabinet')}
        error=np.abs(d['q']-replay['home'][lane]).max(1)
        base=np.linalg.norm(d['cabinet'][:,:3]-replay['start'][lane,-17:-14],axis=1)
    caps=[cv2.VideoCapture(str(folder/(record+suffix+'.mp4'))) for suffix in ('','_sensor')]
    assert all(c.get(7)==60 and c.get(5)==5 for c in caps)
    title=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',23)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19)
    small=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',17)
    output=OUT/'V42_拉开后的实际动作.mp4'
    with imageio.get_writer(output,fps=5,codec='libx264',macro_block_size=None,ffmpeg_params=['-threads','1']) as writer:
        for k in range(60):
            i=k*4;flag='原评估时段' if i<120 else '延长观察'
            im=Image.new('RGB',(704,420),(22,27,32));pen=ImageDraw.Draw(im)
            pen.text((14,8),f'V42 · 5 kg 自由柜     {(i+1)/20:.2f} 秒   {flag}',font=title,fill='white')
            for c,(x,width,label) in zip(caps,((14,393,'侧面'),(430,252,'策略相机'))):
                ok,frame=c.read();assert ok
                pic=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
                h=round(width*pic.height/pic.width)
                if h>252:
                    h=252;width=round(h*pic.width/pic.height)
                pic=pic.resize((width,h),Image.Resampling.LANCZOS)
                im.paste(pic,(x,82+(252-h)//2))
                pen.text((x,48),label,font=font,fill='#e3e9ed')
            command=d['raw'][i,-1]
            grip='合爪' if command>.05 else ('开爪' if command<-.05 else '保持')
            grasp='夹住' if d['grasp'][i] else '未夹住'
            pen.text((14,344),f'抽屉开度 {100*d["extension"][i]:.1f} cm    把手检测 {grasp}    策略指令 {grip}    指间距 {1000*d["gap"][i]:.0f} mm',font=small,fill='white')
            pen.text((14,380),f'柜体位移 {100*base[i]:.1f} cm    距初始姿态最远关节 {error[i]:.2f} rad',font=small,fill='#d5e7ec')
            writer.append_data(np.asarray(im))
    for c in caps:c.release()
    cap=cv2.VideoCapture(str(output));assert cap.get(7)==60 and cap.get(5)==5
    cap.set(1,59);ok,frame=cap.read();assert ok
    cv2.imencode('.png',frame)[1].tofile(str(OUT.parents[1]/'tmp/drawer_v42_opened_last_frame.png'));cap.release()
    print('first grasp/open seconds',[(np.flatnonzero(d[k])[0]+1)/20 for k in ('grasp','opened')],
          'end extension/grip mm',d['extension'][-1]*1000,d['gap'][-1]*1000,
          'end cabinet movement cm',base[-1]*100,'end joint error',error[-1])
    print('Max absolute difference from original lane',comparison)


if __name__=='__main__':
    main()
