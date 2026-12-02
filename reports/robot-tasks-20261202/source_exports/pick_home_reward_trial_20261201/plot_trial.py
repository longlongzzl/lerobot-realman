from pathlib import Path
import os
import json
import shutil
import numpy as np
project=Path('D:/codex_project/机器人')
dest=project/'outputs/Pick_回位奖励微调实测_20261201'
os.environ['MPLCONFIGDIR']=str(project/'tmp/pick_home_reward_trial_20261201/mpl_cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
src=json.loads((dest/'Pick_回位奖励微调_实测结果.json').read_text(encoding='utf-8'))
font=Path('C:/Windows/Fonts/msyh.ttc')
font_manager.fontManager.addfont(str(font))
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(font)).get_name(),'axes.unicode_minus':False,'font.size':10})
curve=[r for r in src['train_and_original_test_curve'] if r['A']['seed']==20261010]
x=[v['A']['step']/10000 for v in curve]
fig,axes=plt.subplots(2,1,figsize=(8.2,5.5),sharex=True,gridspec_kw={'hspace':.34})
fig.subplots_adjust(left=.12,right=.96,top=.85,bottom=.18)
fig.suptitle('Pick 奖励微调：固定场景的学习曲线',x=.12,ha='left',y=.96,fontsize=16,fontweight='bold')
for ax, key, title, ylabel in [(axes[0],'all_capped_mean','全体 32 局的末帧误差评分','rad'),(axes[1],'held','末帧仍持物','局 / 32')]:
    for role,color,style,label in [('A','#667785','--','原奖励 k=1'),('B','#0c786a','-','新奖励 α=0.5')]:
        series=[v[role][key] for v in curve]
        ax.plot(x,series,color=color,linestyle=style,marker='o',markersize=3.8,linewidth=2,label=label)
    ax.set_title(title,loc='left',fontweight='bold',fontsize=11,pad=6)
    ax.set_ylabel(ylabel)
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['bottom','left']].set_color('#bfc9cf')
    ax.grid(axis='y',color='#e6ecee',linewidth=.8)
axes[0].legend(loc='upper right',frameon=False,ncols=2,fontsize=9)
axes[1].set_ylim(0,32.8);axes[1].set_yticks([0,8,16,24,32])
axes[1].set_xlabel('新增训练步数 / 万步')
axes[1].set_xticks([0,40.96,81.92,122.88,163.84,204.8],['0','40.96','81.92','122.88','163.84','204.8'])
axes[1].set_xlim(-2,207)
fig.text(.12,.047,'固定种子 20261010。上图未持物的局按 3 rad 计，持物局的误差亦以 3 rad 为上限。\n结论另用每版 96 局的新场景检验，两图使用相同的固定开发场景。',fontsize=8.4,color='#425463')
out=dest/'Pick_回位奖励微调_学习曲线.png'
fig.savefig(out,dpi=170,facecolor='white')
plt.close(fig)
shutil.copyfile(out,Path(r'C:/Users/86156/Documents/Codex/2026-12-01/bang/outputs')/out.name)

