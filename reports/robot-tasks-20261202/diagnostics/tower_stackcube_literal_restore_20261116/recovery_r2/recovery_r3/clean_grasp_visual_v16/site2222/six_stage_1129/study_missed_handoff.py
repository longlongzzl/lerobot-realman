from pathlib import Path
import numpy as np
base=Path('D:/codex_project/机器人/tmp/tower_pad_trace_20261201')
for seed,lane in [(554063,10),(30002,6),(30001,29),(30001,28)]:
    a=np.load(base/f'jaw_{seed}.npz')['values'][:,lane];s=a[:,56:];d=a[:,35:38]-a[:,42:45];dist=np.linalg.norm(d[:,:2],axis=-1)*1000;gap=(d[:,2]-.045)*1000
    held=s[:,3]>.5
    h=np.where(s[:,14]>.5)[0][0];t=np.where(held[:h-1]&~held[1:h])[0][-1]+1
    print(seed,lane,'max gap while held',round(max(gap[:h][held[:h]]),1),'drop',t)
    for i in range(max(0,t-6),min(h,t+5)):
        print(i,'xy/z',np.round([dist[i],gap[i]],1),'held/touch/selftable/arm',s[i,[3,5,8,9]].astype(int),'open',round(s[i,2],2),'base F',round(s[i,15],2),'pose',s[i,11])

