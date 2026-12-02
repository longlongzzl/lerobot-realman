from pathlib import Path
import sys,json,subprocess
import numpy as np
from PIL import Image,ImageDraw
d=Path(__file__).resolve().parent
sys.path[:0]=[str(d.parent/'pen_xy_research12h_20261122'),str(d.parent/'pen_start_mix_B_4m_replacement_20261120/payload')]
from quality import Quality
from make_media import text,exe
def longest(flags):
 cuts=np.diff(np.r_[0,flags.astype(int),0])
 lengths=np.flatnonzero(cuts==-1)-np.flatnonzero(cuts==1)
 return int(max(lengths,default=0))
def assess(data,i,baseline):
 t0=int(data['first'][i]);lift=int(data['lift'][i])
 assert t0>=0 and np.array_equal(data['action'][:t0,i],baseline['action'][:t0,i])
 assert np.array_equal(data['pen_pose'][:t0+1,i],baseline['pen_pose'][:t0+1,i])
 held=data['is_grasped'][:,i].astype(bool)
 if lift>=0:assert held[lift-9:lift+1].all()
 off=~data['pen_touching_table'][:,i].astype(bool)
 z=data['pen_center_z'][:,i]
 strict=held&off&(z>.060)&(data['pen_lower_tip_z'][:,i]>.025)
 q=Quality(223011,i)
 for t in range(len(z)):
  row={k:data[k][t,i].item() for k in ('is_grasped','grasp_target_dist','gripper_closed_fraction','approach_down_score','tcp_jaw_to_pen_perp_score','self_coll','arm_touching_table','pen_center_z','pen_lower_tip_z','robot_pen_force','finger_table_force','success')}
  row.update(post_step=t>0,pen_pose=data['pen_pose'][t,i].tolist());q.observe(t,row)
 result=q.result()
 result.update(first=t0,lift=lift,longest_hold=longest(held),longest_held_airborne=longest(held&off),first_held_airborne=next((int(t) for t in np.flatnonzero(held&off)),None),longest_strict_lift=longest(strict),end_strict=bool(strict[-1]),max_rise_mm=float((z[t0:].max()-z[t0])*1000),end_rise_mm=float((z[-1]-z[t0])*1000),end_table=bool(not off[-1]),max_jaw_command=float(((data['action'][t0:,i,-1]+1)*.5).max()),prehold_push_mm=result['first_grasp']['translation_m']*1000,actual_jaw=float(data['gripper_closed_fraction'][-1,i]))
 return result

def make_video(groups,i,summaries):
 path=d/f'场景{i+1}_收紧与提笔.mp4'
 cmd=[str(exe),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x618','-r','10','-i','pipe:0','-an','-c:v','libx264','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(path)]
 proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
 for j in range(len(groups[0]['video'])):
  t=j*2;im=Image.new('RGB',(960,618),'#f5f5f2');dr=ImageDraw.Draw(im)
  text(dr,(12,6),f'场景 {i+1}　夹稳半秒后垂直提笔',23);text(dr,(710,9),f'{t/20:.1f} 秒　原速',18)
  for n,(data,summary,label) in enumerate(zip(groups,summaries,['收紧时继续原机械臂动作','收紧时保持首次抓住的手臂位姿'])):
   x=12+478*n;text(dr,(x,45),label,20);im.paste(Image.fromarray(data['video'][j,i]).resize((450,450),Image.Resampling.NEAREST),(x,80))
   grip=data['gripper_closed_fraction'][t,i];z=data['pen_center_z'][t,i];dz=1000*(z-data['pen_center_z'][summary['first'],i])
   phase='靠近' if t<data['trigger'][i] else '慢闭爪' if t<summary['first'] else '首次抓住后收紧'
   if 0<=summary['lift']<=t:phase='夹稳后提笔'
   state=('已夹住' if data['is_grasped'][t,i] else '未夹住')+'，'+('笔接触桌面' if data['pen_touching_table'][t,i] else '未检测到笔桌接触')
   text(dr,(x,540),f'{phase}　实际闭合 {grip:.0%}',17)
   text(dr,(x,575),state+(f'　笔升高 {dz:.1f} mm' if t>=summary['first'] else ''),16)
  proc.stdin.write(im.tobytes())
 proc.stdin.close();assert proc.wait()==0
 subprocess.run([str(exe),'-v','error','-i',str(path),'-f','null','-'],check=True)
def main():
 modes=['replay_until_stable','hold_pose_on_grasp']
 groups=[]
 for m in modes:
  with np.load(d/(m+'.npz')) as f:groups.append({k:f[k] for k in f.files})
 with np.load(d.parent/'pen_aligned_jaw_replay_20261127/slow.npz') as baseline:
  out={}
  for i in range(2):
   results=[assess(data,i,baseline) for data in groups]
   out[str(i+1)]=dict(zip(modes,results))
   make_video(groups,i,results)
 (d/'results.json').write_text(json.dumps(out,indent=2),encoding='utf8')
 print({i:{mode:[val[k] for k in ('first','lift','longest_hold','longest_strict_lift','end_strict','max_rise_mm','prehold_push_mm')] for mode,val in row.items()} for i,row in out.items()},flush=True)
if __name__=='__main__':main()
