"""Selected appearance tracker using only current RGB and an initial point.
Not a semantic detector. Color changes, touching lookalikes and hidden appearance
are unsupported; ambiguity/loss latches, and no actuation is part of this module.
"""
import hashlib,math
import numpy as np

DEFAULTS=dict(chroma_radius=.10,min_intensity=35,min_component_area=6,max_component_area=1000,min_area_ratio=.55,max_area_ratio=2.0,max_center_step=12.0)

def digest_rgb(rgb):
    a=np.asarray(rgb)
    if a.shape!=(128,128,3) or a.dtype!=np.uint8:raise ValueError('RGB128 uint8 required')
    return hashlib.sha256(a.tobytes()).hexdigest()

def components(mask):
    h,w=mask.shape;seen=np.zeros_like(mask,dtype=bool);out=[]
    for y,x in zip(*np.where(mask)):
        if seen[y,x]:continue
        stack=[(int(y),int(x))];seen[y,x]=True;pixels=[]
        while stack:
            yy,xx=stack.pop();pixels.append((yy,xx))
            for yn,xn in ((yy-1,xx),(yy+1,xx),(yy,xx-1),(yy,xx+1)):
                if 0<=yn<h and 0<=xn<w and mask[yn,xn] and not seen[yn,xn]:seen[yn,xn]=True;stack.append((yn,xn))
        a=np.array(pixels);out.append(dict(area=len(pixels),bbox=[int(a[:,0].min()),int(a[:,1].min()),int(a[:,0].max()+1),int(a[:,1].max()+1)],center=[float(a[:,0].mean()),float(a[:,1].mean())],pixels=pixels))
    return out

class SelectedInstance:
    def __init__(self,label,config=None):
        if label not in ('object','goal'):raise ValueError('explicit role required')
        self.label=label;self.config=dict(DEFAULTS if config is None else config);self.blocked=False;self.last_frame=-1;self.reference=None;self.anchor=None;self.identity=None
    def _candidates(self,rgb):
        f=rgb.astype(np.float64);chroma=f/np.maximum(f.sum(-1,keepdims=True),1.)
        mask=(np.linalg.norm(chroma-self.reference,axis=-1)<=self.config['chroma_radius'])&(f.mean(-1)>=self.config['min_intensity'])
        return [c for c in components(mask) if self.config['min_component_area']<=c['area']<=self.config['max_component_area']]
    def initialize(self,rgb,point_yx,*,scene,epoch,frame=0):
        if self.reference is not None:raise ValueError('new instance object required to reselect')
        digest=digest_rgb(rgb);y,x=point_yx
        if type(y) is not int or type(x) is not int or not 2<=y<126 or not 2<=x<126:raise ValueError('interior pixel selection')
        if type(epoch) is not int or epoch<0 or frame!=0 or not isinstance(scene,str) or not scene:raise ValueError('new capture identity')
        patch=rgb[y-1:y+2,x-1:x+2].astype(float);self.reference=np.median((patch/np.maximum(patch.sum(-1,keepdims=True),1.)).reshape(-1,3),axis=0)
        matches=[c for c in self._candidates(rgb) if (y,x) in c['pixels']]
        if len(matches)!=1:raise ValueError('selected pixel has no unique appearance component')
        self.anchor=matches[0];self.initial_area=self.anchor['area'];self.scene=scene;self.epoch=epoch;self.last_frame=0
        self.identity=hashlib.sha256((self.label+'|'+scene+'|'+str(epoch)+'|'+digest+'|'+str(point_yx)).encode()).hexdigest()
        return self._result(frame,digest,'selected',matches,[],self.anchor)
    def _result(self,frame,digest,status,candidates,eligible,chosen=None):
        compact=lambda c:{k:c[k] for k in ('bbox','center','area')}
        return dict(frame=frame,scene=self.scene,epoch=self.epoch,role=self.label,selected_identity=self.identity,rgb_sha256=digest,status=status,blocked=self.blocked,selected_component=compact(chosen) if chosen else None,candidates=[compact(c) for c in candidates],eligible=[compact(c) for c in eligible],action_authorized=False,mechanical_grasp_verified=False)
    def observe(self,rgb,*,scene,epoch,frame):
        digest=digest_rgb(rgb)
        if self.reference is None:raise ValueError('select initial point first')
        if scene!=self.scene or epoch!=self.epoch or type(frame) is not int or frame!=self.last_frame+1:
            self.blocked=True;return self._result(frame,digest,'stale_or_reset',[],[])
        self.last_frame=frame;candidates=self._candidates(rgb);eligible=[]
        for c in candidates:
            distance=math.dist(c['center'],self.anchor['center']);ratio=c['area']/self.initial_area
            if distance<=self.config['max_center_step'] and self.config['min_area_ratio']<=ratio<=self.config['max_area_ratio']:eligible.append(c)
        if self.blocked:return self._result(frame,digest,'latched_no_reassociation',candidates,eligible)
        if len(eligible)!=1:
            self.blocked=True;return self._result(frame,digest,'ambiguous' if len(eligible)>1 else 'lost_or_occluded_or_appearance_changed',candidates,eligible)
        chosen=eligible[0];self.anchor=chosen
        return self._result(frame,digest,'tracked',candidates,eligible,chosen)
