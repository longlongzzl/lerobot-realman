"""Plot actual single-control measurements around two independent native placement failures."""
import json
import os
from pathlib import Path

root = Path('D:/codex_project/机器人')
os.environ['MPLCONFIGDIR'] = str(root / 'tmp' / 'matplotlib')
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt, ticker
import numpy as np

font_manager.fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
font_manager.fontManager.addfont('C:/Windows/Fonts/msyhbd.ttc')
plt.rcParams.update({'font.family':'Microsoft YaHei', 'axes.unicode_minus':False,
    'font.size':11, 'axes.titlesize':13, 'axes.titleweight':'bold', 'axes.labelcolor':'#28343c',
    'text.color':'#192c36', 'xtick.color':'#40545f', 'ytick.color':'#40545f'})
here = Path(__file__).resolve().parent
reply = json.loads((here / 'read_goal_reward_figure.result.json').read_bytes())
assert reply['rc'] == 0
side, topple = (reply['data'][k] for k in ('side','topple'))
def values(rows, key):
    return np.array([row[key] for row in rows])
def panel(ax, title, unit, ticks, lim, event):
    ax.set_title(title, loc='left', pad=12)
    ax.set_ylabel(unit)
    ax.set_xlim(lim)
    ax.set_xticks(ticks)
    ax.grid(axis='y', color='#dfe6e9', linewidth=.75)
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['left','bottom']].set_color('#b8c6cc')
    ax.axvline(event, color='#687d88', linestyle=(0,(2,3)), linewidth=1.1)
    ax.tick_params(length=3, labelsize=9)
def legend(ax):
    ax.legend(loc='upper right', fontsize=9, frameon=True, framealpha=.94,
        facecolor='white', edgecolor='none', labelspacing=.25)

fig, axes = plt.subplots(2, 2, figsize=(11.2,7.45))
fig.patch.set_facecolor('white')
fig.subplots_adjust(left=.085, bottom=.135, right=.973, top=.815, hspace=.69, wspace=.23)
fig.text(.085,.956,'绿块的放置目标与红块失稳后的实际奖励',fontsize=21,weight='bold',ha='left')
fig.text(.085,.91,'两个从 HOME 自主执行的回合。每条曲线均按控制步读取，奖励使用训练时的归一化数值。', fontsize=10.5,color='#40545f')
t = values(side, 't')
a,b,c,d = axes.flatten()
panel(a,'绿块靠近红块时的误差','毫米',[175,185,195,205,215,225],(173,225),211)
a.plot(t,values(side,'xy_mm'),color='#21618f',lw=2.4,label='水平距离')
a.plot(t,values(side,'z_mm'),color='#ba610d',lw=2.4,label='相对最终目标的高度')
a.axhline(0,color='#647783',lw=.9)
a.axhline(30,color='#a6b6bc',ls='--',lw=.95)
a.annotate('远处搬运目标 +30 mm',xy=(174,30),xytext=(0,4),textcoords='offset points',fontsize=8,color='#536770')
a.set_ylim(-46,118)
legend(a)
panel(b,'绿块侧碰后，底层失稳','每步奖励',[175,185,195,205,215,225],(173,225),211)
b.plot(t,values(side,'paid'),color='#263b47',lw=2.4,label='总奖励')
b.plot(t,values(side,'ca')/8,color='#24755f',lw=2,label='绿块奖励分量')
b.set_ylim(-.08,2.17)
legend(b)
b.annotate('首次接触，第 211 步',xy=(211,.82),xytext=(187,1.72),fontsize=9,
    arrowprops=dict(arrowstyle='->',color='#5a6e78',lw=.9))
for ax in (a,b):
    ax.set_xlabel('控制步 · 1,008 万步模型', fontsize=9)
t = values(topple,'t')
panel(c,'红块稳定叠好后被碰倒','红块倾角（度）',[180,190,200,210,220],(180,220),200)
c.plot(t,values(topple,'tilt'),color='#ac4c3b',lw=2.4)
c.axhline(30,color='#a6b6bc',ls='--',lw=1)
c.annotate('30°',xy=(181,30),xytext=(0,4),textcoords='offset points',fontsize=9,color='#536770')
c.set_ylim(-5,107)
panel(d,'翻倒时的奖励变化','每步奖励',[180,190,200,210,220],(180,220),200)
d.plot(t,values(topple,'paid'),color='#263b47',lw=2.4,label='总奖励')
d.plot(t,values(topple,'upper')/8,color='#24755f',lw=2,label='绿块奖励分量')
d.set_ylim(-.08,1.95)
legend(d)
d.annotate('第 200 步，总奖励 0.129',xy=(200,values(topple,'paid')[20]),xytext=(184,.48),
    fontsize=9,arrowprops=dict(arrowstyle='->',color='#5a6e78',lw=.9))
for ax in (c,d):
    ax.set_xlabel('控制步 · 1,511 万步模型', fontsize=9)
for ax in (b,d):
    ax.yaxis.set_major_locator(ticker.MultipleLocator(.5))
fig.text(.085,.044,'上排为种子 30007 的第 24 号环境。下排为种子 30005 的第 4 号环境，该回合红块翻倒前尚未抓起绿块。',
         fontsize=9.2,color='#40545f')
path = root / 'outputs/Tower_三木块_PPO_20261126/绿块搬运奖励/绿块目标与红块失稳奖励.png'
fig.savefig(path,dpi=155,facecolor='white')
plt.close(fig)
print(path)
