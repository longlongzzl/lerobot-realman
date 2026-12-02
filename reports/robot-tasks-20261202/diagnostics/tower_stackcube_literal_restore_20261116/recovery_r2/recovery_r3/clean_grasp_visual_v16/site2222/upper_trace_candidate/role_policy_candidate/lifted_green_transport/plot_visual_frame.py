"""Show localization on the actual physical camera and the actor's corresponding second-layer image."""
from base64 import b64decode
import json
import os
from pathlib import Path

root=Path('D:/codex_project/机器人')
os.environ['MPLCONFIGDIR']=str(root/'tmp/matplotlib')
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt, patheffects as pe
from matplotlib.lines import Line2D
import numpy as np

font_manager.fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
font_manager.fontManager.addfont('C:/Windows/Fonts/msyhbd.ttc')
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':12})
receipt=json.loads(Path(__file__).with_name('export_visual_frame_2050.result.json').read_bytes())
assert receipt['rc']==0
d=receipt['data']
assert (d['seed'],d['lane'],d['tick'])==(30005,22,200)
imgs=[np.frombuffer(b64decode(d[k],validate=True),dtype=np.uint8).reshape(128,128,3) for k in ('raw','role')]
fig,axes=plt.subplots(1,2,figsize=(9.2,4.85))
fig.subplots_adjust(left=.04,right=.96,top=.8,bottom=.22,wspace=.04)
fig.text(.04,.947,'抓住绿块后，策略看到的支撑块位置',size=19,weight='bold',color='#1c3540')
fig.text(.04,.884,'2,519 万步模型 · 回合第 200 步，夹爪持有绿块 · 同一帧的相同区域',size=10.5,color='#415e68')
markers=[('o','white','红块可见区域中心'),('+','#30e3ff','策略检测框中心'),('D','#ffe377','绿块最终目标的投影')]
def point(ax,pos,marker,color):
    point=ax.plot(pos[1],pos[0],ms=10 if marker!='+' else 14,mew=1.8,marker=marker,mfc='none',
        mec=color,ls='none')[0]
    point.set_path_effects([pe.withStroke(linewidth=3,foreground='#172025'),pe.Normal()])
for ax,img,field,title in zip(axes,imgs,['raw_red','support'],['物理摄像头原图','第二层策略输入']):
    ax.imshow(img,interpolation='nearest')
    ax.set_xlim(41,123)
    ax.set_ylim(115,53)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():side.set_visible(False)
    ctr=np.array(d['red_center'])
    pred=np.array(d[field])
    err=np.linalg.norm(ctr-pred)
    ax.set_title(title+'     误差 %.2f 像素'%err,fontsize=12,loc='left',pad=6,color='#203c48')
    if err>1:
        ax.plot([ctr[1],pred[1]],[ctr[0],pred[0]],color='white',ls=':',lw=1.2)
    for xy,(marker,color,_) in zip([ctr,pred,d['goal']],markers):
        point(ax,xy,marker,color)
legend=[Line2D([],[],marker=m,markersize=9,mew=1.8,mfc='none',mec=('darkslategray' if c=='white' else ('#087689' if m=='+' else '#9b6506')),ls='none',label=label) for m,c,label in markers]
fig.legend(handles=legend,ncol=3,loc='lower center',bbox_to_anchor=(.5,.065),frameon=False,fontsize=10)
outfile=root/'outputs/Tower_三木块_PPO_20261126/绿块搬运奖励/原图与第二层支撑框_25190400.png'
fig.savefig(outfile,dpi=160,facecolor='white')
plt.close(fig)
print(outfile)
