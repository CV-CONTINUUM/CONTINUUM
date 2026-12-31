"""One ByteTrack session per input, with gap outputs kept out of observations."""
import numpy as np
from display_rule import withheld_reason
from types import SimpleNamespace
from threading import Lock
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.engine.results import Boxes
from ultralytics.trackers.basetrack import BaseTrack

mutex=Lock()
class Recovery:
    def __init__(self):
        self.args=SimpleNamespace(track_buffer=90,track_high_thresh=.25,track_low_thresh=.1,
                                  new_track_thresh=.25,match_thresh=.8,fuse_score=True)
        with mutex:
            self.bt=BYTETracker(self.args)
        self.serial=0
        self.prev={}
        self.motion={}
        self.gap=0
        self.held=None

    def step(self,dets,method,threshold=.25):
        self.args.track_high_thresh=self.args.new_track_thresh=threshold
        self.args.track_low_thresh=min(.1,threshold*.4)
        arr=np.array([] if dets is None else dets,dtype=np.float32).reshape(-1,5)
        boxes=Boxes(np.column_stack([arr,np.zeros(len(arr),np.float32)]),(1,1))
        # Ultralytics keeps a global counter. Isolate concurrent camera sessions.
        with mutex:
            BaseTrack._count=self.serial
            result=self.bt.update(boxes)
            self.serial=BaseTrack._count
        if dets is not None:
            now={int(r[4]):np.array(r[:4],float) for r in result}
            self.motion={}
            for k,b in now.items():
                if not self.gap and k in self.prev:
                    delta=b-self.prev[k]
                    self.motion[k]=(delta[:2]+delta[2:])/2
            self.prev=now
            self.gap=0
            self.held=len(now)
            tracks=[(int(r[4]),r[:4].tolist(),float(r[5])) for r in result]
            return dict(tracks=tracks,raw=len(tracks),held=self.held,gap=0)
        self.gap+=1
        predictions={tr.track_id:tr.xyxy for tr in self.bt.lost_stracks}
        tracks=[]
        raw=0
        withheld={}
        for k,b in self.prev.items():
            v=self.motion.get(k)
            if method in ('Kalman','Display'):
                if k not in predictions:continue
                box=predictions[k]
            elif method=='Velocity':
                if v is None:continue
                box=b+self.gap*np.tile(v,2)
            elif method=='Hold':box=b
            else:continue
            raw+=1
            if method=='Display':
                reason=withheld_reason(self.gap,b,v)
                if reason:
                    withheld[reason]=withheld.get(reason,0)+1
                    continue
            tracks.append((k,box.tolist(),None))
        return dict(tracks=tracks,raw=raw,held=self.held,gap=self.gap,withheld=withheld)

def interpolate(frames):
    left=-1
    for i,r in enumerate(frames):
        if r['gap']:continue
        if left>=0 and i>left+1:
            end={k:np.asarray(b) for k,b,_ in r['tracks']}
            for j in range(left+1,i):
                f=(j-left)/(i-left)
                items=[(k,((1-f)*np.asarray(b)+f*end[k]).tolist(),None)
                       for k,b,_ in frames[left]['tracks'] if k in end]
                frames[j].update(tracks=items,raw=len(items))
        left=i
