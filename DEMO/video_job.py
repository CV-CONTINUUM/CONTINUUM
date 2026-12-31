"""Recover display tracks, then render in a second bounded-memory pass."""
import csv,time,json,subprocess,math,base64
from collections import deque
from recovery import Recovery,interpolate
from tracking import gaps

def mask(n,fps,o):
    if not o['burst']:
        return gaps(n,o['loss'],o['seed'])-{0,1,n-1}
    length=max(1,round(fps*o['burst']))
    if n<length+3:raise ValueError('Choose a shorter interruption or a longer clip.')
    start=2+round((n-length-3)*o['offset']/100)
    return set(range(start,start+length))

def process(src,folder,options,infer,update):
    import cv2,imageio_ffmpeg
    start=time.perf_counter()
    cap=cv2.VideoCapture(str(src))
    frames=[]
    device='CPU'
    try:
        fps=cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps<=0:raise ValueError('Video has no readable frame rate. Try an H.264 MP4.')
        # Container frame counts can be wrong, especially for variable-rate recordings.
        n=0
        update(dict(state='scanning',done=0,total=0))
        while cap.grab():
            n+=1
            if n%30==0:update(dict(state='scanning',done=n,total=0))
        if not n:raise ValueError('Cannot decode the video. Try an H.264 MP4.')
        original=n
        cap.release()
        cap=cv2.VideoCapture(str(src))
        seen=set()
        missing=mask(n,fps,options)
        tracker=Recovery()
        conf=options['conf']
        method=options['method']
        synthetic=method in ('Repeat','Blend')
        left=None
        previous=-1
        recent=deque(maxlen=48)
        lost_so_far=0
        update(dict(state='running',done=0,total=n,unique_ids=0,device=device))
        analysis_start=time.perf_counter()
        last_preview=0
        for t in range(n):
            ok,im=cap.read()
            if not ok:raise ValueError(f'Unable to decode frame {t+1}.')
            if t in missing:continue
            h,w=im.shape[:2]
            scale=min(1,960/max(w,h))
            W,H=max(2,int(w*scale)//2*2),max(2,int(h*scale)//2*2)
            right=cv2.resize(im,(W,H))
            for j in range(previous+1,t+1):
                hidden=j<t
                d=None
                if not hidden or synthetic:
                    sample=right
                    if hidden:
                        fraction=(j-previous)/(t-previous)
                        sample=left if method=='Repeat' else cv2.addWeighted(left,1-fraction,right,fraction,0)
                    d,device=infer(options['name'],options['device'],sample,min(.1,conf*.4),options['size'])
                r=tracker.step(d,method,conf)
                if synthetic and hidden:
                    r.update(held=frames[previous]['held'],gap=j-previous,
                             tracks=[(k,box,None) for k,box,c in r['tracks']])
                if not hidden:
                    seen.update(k for k,_,_ in r['tracks'])
                frames.append(r)
                progress=dict(state='running',unique_ids=len(seen),done=j+1,total=n,device=device)
                if options.get('live_preview'):
                    lost_so_far+=int(hidden)
                    recent.append(('estimated' if r['tracks'] else 'missing') if hidden else 'observed')
                    now=time.perf_counter()
                    if now-last_preview>=1/24 or j==n-1 or hidden:
                        jpeg=None
                        if not hidden:
                            ok,encoded=cv2.imencode('.jpg',right,[cv2.IMWRITE_JPEG_QUALITY,80])
                            if ok:jpeg=base64.b64encode(encoded).decode('ascii')
                        if hidden or jpeg:
                            progress['preview']=dict(**r,jpeg=jpeg,w=W,h=H,missing=hidden,
                                lost=lost_so_far,timeline=list(recent),fps=fps,
                                rate=(j+1)/max(.001,now-analysis_start))
                            last_preview=now
                update(progress)
            previous,left=t,right
    finally:cap.release()
    if options['method']=='M1':interpolate(frames)
    elapsed=time.perf_counter()-start
    update(dict(state='encoding',encoded=0,done=n,total=n,device=device))
    cap=cv2.VideoCapture(str(src))
    procs=[]
    observed=estimated=0
    try:
        for name in ('clean','result'):
            procs.append(subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r',str(fps),'-i','-','-c:v','libx264','-threads','2','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(folder/(name+'.mp4'))],stdin=subprocess.PIPE))
        with (folder/'tracks.csv').open('w',newline='') as f:
            out=csv.writer(f)
            out.writerow('frame timestamp_s missing track_id x1 y1 x2 y2 confidence source raw_count last_observed gap_step'.split())
            for t,r in enumerate(frames):
                if t%10==0:update(dict(state="encoding",encoded=t+1,done=n,total=n,device=device))
                ok,im=cap.read()
                if not ok:raise ValueError('Video replay failed.')
                im=cv2.resize(im,(W,H))
                lost=t in missing
                tracks=r['tracks']
                if lost:
                    im[:]=(30,21,11)
                    estimated+=len(tracks)
                    cv2.putText(im,f"Gap {r['gap']/fps:.2f}s | Last count {r['held']} | "+(f'{len(tracks)} estimates' if tracks else 'Locations unavailable'),(8,21),0,min(.55,W/850),(50,175,255),1)
                else:observed+=len(tracks)
                procs[0].stdin.write(im.tobytes())
                prefix=[t+1,t/fps,int(lost)]
                suffix=[r['raw'],r['held'],r['gap']]
                for k,box,c in tracks:
                    x,y,X,Y=map(round,box)
                    color=(50,175,255) if lost else (135,230,90)
                    if lost:
                        for a in range(x,X,12):
                            for v in (y,Y):cv2.line(im,(a,v),(min(X,a+7),v),color,2)
                        for a in range(y,Y,12):
                            for u in (x,X):cv2.line(im,(u,a),(u,min(Y,a+7)),color,2)
                    else:cv2.rectangle(im,(x,y),(X,Y),color,2)
                    cv2.putText(im,f'#{k} EST' if lost else f'#{k} {c:.2f}',(max(0,x),max(17,y-5)),0,.5,color,2)
                    out.writerow(prefix+[k,*box,c,'estimated' if lost else 'observed']+suffix)
                if not tracks:out.writerow(prefix+['']*6+['unavailable' if lost else 'empty']+suffix)
                procs[1].stdin.write(im.tobytes())
    finally:
        cap.release()
        for proc in procs:
            try:proc.stdin.close()
            except BrokenPipeError:pass
        codes=[p.wait() for p in procs]
    if any(codes):raise RuntimeError('MP4 encoding failed.')
    summary=dict(state='done',unique_ids=len(seen),done=n,total=n,original_frames=original,device=device,source_fps=fps,processed_fps=n/elapsed,lost=len(missing),observed=observed,estimated=estimated,seconds=time.perf_counter()-start,model=options['name'],method=options['method'],confidence=conf,resolution=options['size'] if options['name'].startswith('YOLO') else '640/1024',options=options,missing_frames=[i+1 for i in sorted(missing)])
    summary['raw_gap_predictions']=sum(r['raw'] for r in frames if r['gap'])
    summary['withheld_by_reason']={reason:sum(r.get('withheld',{}).get(reason,0) for r in frames)
                                   for reason in ('no_history','past_window','high_travel')}
    summary['end_to_end_fps']=n/summary['seconds']
    summary['tracker']='Ultralytics ByteTrack, 90-step buffer'
    if options['method']=='Display':
        summary['display_rule']=dict(max_steps=6, max_travel_heights=.25, previous_frames=2)
        assert estimated + sum(summary['withheld_by_reason'].values())==summary['raw_gap_predictions']
    (folder/'summary.json').write_text(json.dumps(summary,indent=2))
    update(summary)
