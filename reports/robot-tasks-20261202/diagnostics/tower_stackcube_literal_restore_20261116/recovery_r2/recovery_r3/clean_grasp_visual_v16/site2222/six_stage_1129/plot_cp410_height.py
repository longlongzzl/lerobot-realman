import contextlib,io,runpy
from pathlib import Path
import numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import cv2
with contextlib.redirect_stdout(io.StringIO()):
    x=runpy.run_path(str(Path(__file__).with_name('analyze_cp410_height.py')))
zh=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
plt.rcParams['axes.unicode_minus']=False
o=x['out'];ts=x['ts'];z=x['mid'][:,2]*1000;top=x['top']*1000;xy=x['xy']*1000
origz=x['original_mid'][:,2]*1000
same=(x['j']['report']['qpos_max_abs_diff']<.01 and x['j']['report']['rgb_mean_abs_diff']<3)
ix=int(np.argmin(origz))
v=cv2.VideoCapture(str(next(o.glob('*第410轮*.mp4'))))
v.set(cv2.CAP_PROP_POS_FRAMES,ix);got,img=v.read();v.release();assert got
fig=plt.figure(figsize=(10.6,4.25),facecolor='white')
gs=fig.add_gridspec(1,2,width_ratios=(.85,1.7),left=.035,right=.98,top=.86,bottom=.18,wspace=.21)
pic=fig.add_subplot(gs[0]);pic.imshow(img[:,:,::-1]);pic.axis('off');pic.set_title('原视频 · %.1f 秒'%(ix/5),fontproperties=zh,fontsize=13)
ax=fig.add_subplot(gs[1])
ax.axhspan(0,40,facecolor='#fae8e1',alpha=.9)
ax.axhline(40,color='#bf553e',linestyle='--',lw=1.3)
ax.text(0.15,42,'红块顶面  40 mm',fontproperties=zh,fontsize=10,color='#963e2e')
ax.axhline(20,color='#bf553e',lw=1,ls=':')
ax.text(.15,21.8,'红块中心  20 mm',fontproperties=zh,fontsize=10,color='#963e2e')
if same:ax.plot(ts,z,color='#158675',lw=2,label='物理回放 · 指腹中点')
ax.plot(ts[::4],origz,'o' if same else 'o-',ms=2.5,lw=1.6,color='#253e73',label='录像关节角复算 · 指腹中点')
ax.scatter(ix/5,origz[ix],s=28,color='#253e73',zorder=5)
ax.annotate('%.1f mm'%origz[ix],xy=(ix/5,origz[ix]),xytext=(-42,13),textcoords='offset points',fontsize=10,color='#253e73')
ax.set(xlim=(-.2,15.1),ylim=(0,183),xticks=[0,3,6,9,12,15],yticks=[0,20,40,60,80,100,120,140,160,180])
ax.set_xlabel('时间（秒）',fontproperties=zh);ax.set_ylabel('离桌面高度（毫米）',fontproperties=zh)
ax.grid(axis='y',color='#dedede',alpha=.5);ax.spines[['right','top']].set_visible(False)
ax.legend(prop=zh,loc='upper right',frameon=False)
fig.suptitle('第 410 轮 · 红块抓取高度',fontproperties=zh,fontsize=17,y=.98)
fig.savefig(o/'第410轮视频抓取高度.png',dpi=155);plt.close(fig)

