"""Set existing, trainable actor weights to a neutral absolute jaw position at init."""
import math
import torch

@torch.no_grad()
def initialize(agent,opt):
    # Route the existing public jaw-angle observation through one existing ReLU
    # in each layer. This is only parameter initialization. No forward hook,
    # scripted action, geometric trigger, extra loss or privileged input.
    a,b=agent.feature_net.extractors['state'][0],agent.feature_net.extractors['state'][2]
    h,out=agent.actor_mean[0],agent.actor_mean[-1]
    assert (a.in_features,a.out_features,b.out_features,h.in_features,h.out_features,out.out_features)==(22,256,256,512,256,8)
    i=int(b.weight.norm(dim=0).argmin())
    j=int(h.weight[:,:256].norm(dim=0).argmin())
    k=int(out.weight[:7].norm(dim=0).argmin())
    touched={}
    def setp(t,key,v):
        t[key]=v
        if t not in touched:
            touched[t]=torch.zeros_like(t,dtype=torch.bool)
        touched[t][key]=True
    setp(a.weight,i,0);setp(a.weight,(i,7),1);setp(a.bias,i,0)
    setp(b.weight,(slice(None),i),0);setp(b.weight,j,0);setp(b.weight,(j,i),1);setp(b.bias,j,0)
    setp(h.weight,(slice(None),j),0);setp(h.weight,k,0);setp(h.weight,(k,j),1);setp(h.bias,k,0)
    setp(out.weight,(slice(None),k),0);setp(out.weight,7,0);setp(out.weight,(7,k),2/.91);setp(out.bias,7,-1)
    setp(agent.actor_logstd,(0,7),math.log(.025))
    for t,mask in touched.items():
        for name in ('exp_avg','exp_avg_sq'):
            opt.state[t][name][mask]=0.
    return dict(neurons=[i,j,k],std_raw=.025,affected_entries=sum(int(m.sum()) for m in touched.values()))
