import json,sys,subprocess
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
d=Path(__file__).resolve().parent
sys.path[:0]=[str(d.parent/'pen_xy_research12h_20261122'),str(d.parent/'pen_start_mix_B_4m_replacement_20261120/payload')]
from make_media import text,exe
from quality import Quality

def summary(a,i):
 q=Quality(223011,i)
 for t in range(300):
  s={k:a[k][t,i].item() for k in ('is_grasped','grasp_target_dist','gripper_closed_fraction','approach_down_score','tcp_jaw_to_pen_perp_score','self_coll','arm_touching_table','pen_center_z','pen_lower_tip_z','robot_pen_force','finger_table_force','success')}
  s.update(post_step=t>0,pen_pose=a['pen_pose'][t,i].tolist())
  q.observe(t,s)
 r=q.result();held=a['is_grasped'][:,i].astype(bool)
 off=held&~a['pen_touching_table'][:,i].astype(bool)
 def first(mask):
  ix=np.flatnonzero(mask);return int(ix[0]) if len(ix) else None
 r.update(trigger=int(a['trigger'][i]),held_ticks=int(held.sum()),first_hold=first(held),last_hold=first(held[::-1]),first_held_off_table=first(off),max_z_rise_mm=float((a['pen_center_z'][:,i]-a['pen_center_z'][10,i]).max()*1000),max_actual=float(a['gripper_closed_fraction'][:,i].max()),max_force_N=float(a['robot_pen_force'][:,i].max()),end_table=bool(a['pen_touching_table'][-1,i]),max_motion_xy_after_trigger_mm=float(np.linalg.norm(a['pen_pose'][rstart: ,i,:2]-a['pen_pose'][rstart,i,:2],axis=1).max()*1000) if (rstart:=int(a['trigger'][i]))>=0 else None)
 if r['last_hold'] is not None:r['last_hold']=299-r['last_hold']
 return r

def video(a,b,i,rows):
 path=d/f'场景{i+1}_原指令与慢闭爪.mp4'
 proc=subprocess.Popen([str(exe),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','896x576','-r','10','-i','pipe:0','-an','-c:v','libx264','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)
 for j in range(150):
  t=j*2;im=Image.new('RGB',(896,576),'#f5f5f2');dr=ImageDraw.Draw(im)
  text(dr,(12,5),f'场景 {i+1}　相同机械臂动作',24);text(dr,(640,10),f'{t/20:.1f} 秒　原速',18)
  for col,(data,title,r) in enumerate(zip((a,b),('原策略指令回放','对齐后慢闭爪'),rows)):
   x=10+col*446;text(dr,(x,43),title,20)
   im.paste(Image.fromarray(data['video'][j,i]).resize((424,424),Image.Resampling.NEAREST),(x,74))
   closed=data['gripper_closed_fraction'][t,i]*100
   status='原指令' if col==0 or t<r['trigger'] else '慢闭爪已触发'
   held=bool(data['is_grasped'][t,i]);table=bool(data['pen_touching_table'][t,i])
   text(dr,(x,504),f'{status}　实际闭合 {closed:.0f}%',17)
   event='已夹住' if held else '未夹住'
   if not held and r['first_hold'] is not None and t>r['first_hold']:
    event=f"{r['first_hold']/20:.2f} 秒曾夹住，现已脱开"
   text(dr,(x,536),event+'　'+('笔接触桌面' if table else '未检测到笔桌接触'),16)
  proc.stdin.write(im.tobytes())
 proc.stdin.close();assert proc.wait()==0
 subprocess.run([str(exe),'-v','error','-i',str(path),'-f','null','-'],check=True)

def main():
 orig=d.parent/'pen_segment_continuation_20261125/node_8063232/eval_8063232_223011.npz'
 with np.load(orig) as ref,np.load(d/'control.npz') as ac,np.load(d/'slow.npz') as bc:
  a,b=({k:f[k] for k in f.files} for f in (ac,bc))
  assert np.array_equal(a['action'],ref['original_mean'][:-1,:2])
  assert np.array_equal(a['action'][:,:,:7],b['action'][:,:,:7])
  errors={}
  for k,rk in [('tcp','tcp'),('pen_pose','pen'),('gripper_closed_fraction','gripper_closed_fraction')]:
   errors[k]=float(abs(a[k]-ref['original_'+rk][:,:2]).max())
  results=[]
  for i in range(2):
   start=int(b['trigger'][i]);assert start>=0 and np.array_equal(a['action'][:start,i],b['action'][:start,i])
   pre=float(abs(a['tcp'][:start+1,i]-b['tcp'][:start+1,i]).max())
   pair=[summary(f,i) for f in [a,b]]
   results.append(dict(scene=i+1,pretrigger_tcp_max_m=pre,control=pair[0],slow=pair[1]))
   video(a,b,i,pair)
  out=dict(control_errors_vs_original=errors,identical_7_arm_commands=True,records=results)
  (d/'results.json').write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding='utf8')
  print(json.dumps(out,ensure_ascii=False))
if __name__=='__main__':main()
