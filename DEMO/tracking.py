"""Causal tracker. All boxes are in original pixel coordinates."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from collections import Counter

def overlap(a,b):
    a=np.asarray(a,float).reshape(-1,4)[:,None,:]
    b=np.asarray(b,float).reshape(-1,4)
    area=lambda x: np.maximum(0,x[...,2:]-x[...,:2]).prod(-1)
    inter=np.maximum(0,np.minimum(a[...,2:],b[...,2:])-np.maximum(a[...,:2],b[...,:2])).prod(-1)
    return inter/np.maximum(area(a)+area(b)-inter,1e-8)

def match(iou,gate):
    # One extra valid pair outweighs any possible gain in IoU
    i,j=linear_sum_assignment(np.where(iou>=gate,-iou-iou.size-1,0))
    return [(r,c) for r,c in zip(i,j) if iou[r,c]>=gate]

def gaps(n,percent,seed=447):
    return set(np.random.default_rng(seed).permutation(n)[:round(n*percent/100)])

class Tracker:
    def __init__(self):
        self.active={}
        self.serial=0

    def step(self,t,dets,method):
        # None means missing frame. An empty list is an observed empty frame.
        self.active={k:v for k,v in self.active.items() if t-v[0]<=12}
        ids=list(self.active)
        pred=[x+(t-s)*v for s,x,v in self.active.values()]
        if dets is None:
            if method=='Skip': return []
            return [(k,(p if method=='Velocity' else self.active[k][1]).tolist(),None)
                    for k,p in zip(ids,pred)]
        boxes=[np.array(d[:4],float) for d in dets]
        links={j:ids[i] for i,j in match(overlap(pred,boxes),.25)}
        out=[]
        for j,x in enumerate(boxes):
            if j in links:
                k=links[j]
                s,old,v=self.active[k]
                delta=(x-old)/(t-s)
                vel=np.tile((delta[:2]+delta[2:])/2,2)
            else:
                self.serial+=1
                k=self.serial
                vel=np.zeros(4)
            self.active[k]=(t,x,vel)
            out.append((k,x.tolist(),float(dets[j][4])))
        return out

def score(frames,percent,method):
    dropped=gaps(len(frames),percent)
    tracker=Tracker()
    pairs=Counter()
    gtids=set()
    tids=set()
    last={}
    switches=ng=npred=tp=missgt=hit=gap_pred=0
    errors=[]
    for t,(gt,dets) in enumerate(frames):
        lost=t in dropped
        tracks=tracker.step(t,None if lost else dets,method)
        g=[x[0] for x in gt]
        p=[x[0] for x in tracks]
        gtids.update(g)
        tids.update(p)
        ng+=len(g)
        npred+=len(p)
        mat=overlap([x[1] for x in gt],[x[1] for x in tracks])
        for i,j in zip(*np.where(mat>=.5)): pairs[g[i],p[j]]+=1
        links=match(mat,.5)
        tp+=len(links)
        if lost:
            missgt+=len(g)
            gap_pred+=len(p)
            hit+=len(links)
        for i,j in links:
            switches+=int(g[i] in last and last[g[i]]!=p[j])
            last[g[i]]=p[j]
            if lost:
                diff=np.array(gt[i][1])-tracks[j][1]
                errors.append(np.linalg.norm((diff[:2]+diff[2:])/2))
    weights=np.array([[pairs[g,p] for p in tids] for g in gtids]).reshape(len(gtids),len(tids))
    idtp=weights[linear_sum_assignment(-weights)].sum()
    return dict(loss_pct=percent,method=method,dropped=len(dropped),IDF1=2*idtp/max(1,ng+npred),
        MOTA=1-(ng+npred-2*tp+switches)/max(ng,1),switches=switches,
        gap_recall=hit/missgt if missgt else None,gap_precision=hit/gap_pred if gap_pred else None,
        matched_center_px=float(np.mean(errors)) if errors else None,matched_gap_boxes=hit)
