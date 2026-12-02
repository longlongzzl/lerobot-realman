from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import MaxNLocator

root=Path(__file__).resolve().parent
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,
                     'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
paths=root/'target_ramp'
by=[]
for seed in [942611,942612]:
    d=json.loads((paths/f'parent_{seed}.json').read_bytes())
    with np.load(paths/f'parent_{seed}.npz') as f:
        v=f['values']; home=f['q_home']
        for i,t in enumerate(d['entry_step']):
            if t:
                a=v[t-1:,i]
                by.append(np.column_stack([np.linalg.norm(a[:,:7]-home[i],axis=1),
                                           np.linalg.norm(a[:,7:14]-home[i],axis=1)]))
steps=np.arange(0,min(181,min(map(len,by))))
curves=np.stack([v[steps] for v in by])
fig,(a,b)=plt.subplots(1,2,figsize=(11.1,4.65),gridspec_kw={'width_ratios':[1,1.24]})
fig.subplots_adjust(left=.075,right=.97,bottom=.25,top=.78,wspace=.30)
fig.suptitle('Pick 带物回位的关节轨迹与末帧结果',x=.075,y=.98,ha='left',fontweight='bold',fontsize=17)
for idx,(label,color) in enumerate([('实测关节','#226080'),('驱动目标','#b24b28')]):
    med=np.median(curves[:,:,idx],axis=0)
    a.plot(steps/20,med,color=color,linewidth=2.6,label=label)
a.set(xlabel='夹稳并合格抬升后的时间（秒）',ylabel='到本局 HOME 的关节 L2 误差（rad）',title=f'原抓取策略，{len(by)} 局按首次合格抬升对齐（中位数）')
a.legend(frameon=False,loc='upper left'); a.grid(axis='y',alpha=.16)
summary=json.loads((root/'STUDY_SUMMARY.json').read_bytes())['drive_target_ramp']['conditions']
names=['parent','old_closed','ramp_free','ramp_closed']
labels=['原抓取策略','跟随实测角\n持续闭爪','驱动目标回位\n原策略夹爪','驱动目标回位\n持续闭爪']
xx=np.arange(4);w=.24
for j,(key,label,color) in enumerate([('end_near_target_after_pick','关节到位¹','#a9b9c3'),('physical_held_end','仍然持物','#41818b'),('physical_home_end','严格带物回位','#ba512d')]):
    yy=[summary[n][key] for n in names];bars=b.bar(xx+(j-1)*w,yy,w,color=color,label=label,zorder=3);b.bar_label(bars,padding=1,fontsize=8)
b.set_xticks(xx,labels);b.set(ylabel='回合数（每组 64 局）',ylim=(0,66),title='相同两组评估种子，从自然起点开始')
b.yaxis.set_major_locator(MaxNLocator(5));b.legend(loc='upper center',bbox_to_anchor=(.5,1.02),ncol=3,fontsize=8,frameon=False)
b.grid(axis='y',alpha=.16)
fig.text(.075,.07,'¹ 先达到合格抬升，末帧七轴误差 < 0.20 rad；此项允许空手。严格带物回位还要求持续持物、离桌和低速。',fontsize=9,color='#374957')
fig.savefig(root/'Pick_HOME_机制对照.png',dpi=150,facecolor='white');plt.close(fig)


