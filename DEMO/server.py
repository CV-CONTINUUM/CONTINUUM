"""Loopback-only local inference. Use only trusted trained weights."""
from pathlib import Path
import json,time,threading,asyncio,tempfile,uuid,shutil
from fastapi import FastAPI,WebSocket,WebSocketDisconnect,Request,HTTPException
from fastapi.responses import FileResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware
import hashlib,os
os.environ.update(YOLO_AUTOINSTALL='false',YOLO_OFFLINE='true')
from team_access import HOST, TeamAccess, same_origin
from recovery import Recovery
from video_job import process
from remote_feed import RemoteFeed

ROOT=Path(__file__).resolve().parent
FILES={'YOLO26m · Y3':'Y3.pt','YOLO26m · Y11':'Y11.pt','Faster R-CNN · F3':'F3.pth'}
DIGESTS={'Y3.pt': '652fe4cb14f694d90f325fe5c963364b90851f0138c46ac87c8d9604bb597854', 'Y11.pt': '087125e5fe56dfc3ca16b6214f6865f5c3bb0b8af2c987d6669893adadf42fb6', 'F3.pth': '97bd9aa6839731b5f7cd9734de1a990c9171e8633fe6de748961b57033d5b6d3'}
def verify(path):
    with path.open('rb') as stream:
        h=hashlib.sha256()
        for block in iter(lambda:stream.read(1024**2),b''):
            h.update(block)
    if h.hexdigest()!=DIGESTS[path.name]:
        raise ValueError(f'{path.name} failed verification. Extract a fresh copy of the demo.')

def find_weights_dir():
    # Reuse one complete sibling weights folder across future app updates.
    candidates=[ROOT/'weights']
    try:
        candidates.extend(sorted((p/'weights' for p in ROOT.parent.iterdir() if p.is_dir() and p != ROOT), key=lambda p:p.parent.name))
    except OSError:
        pass
    for folder in candidates:
        if all((folder/name).is_file() for name in DIGESTS):
            return folder
    raise SystemExit('CONTINUUM model weights were not found. Keep Y3.pt, Y11.pt and F3.pth together in a weights folder inside this project or any sibling CONTINUUM project folder. Keep one permanent weights folder beside your project folders; new updates will reuse it automatically.')

WEIGHTS_DIR=find_weights_dir()

app=FastAPI(docs_url=None,redoc_url=None)
app.add_middleware(TrustedHostMiddleware,allowed_hosts=[HOST] if HOST else ['localhost','127.0.0.1'])
app.add_middleware(TeamAccess)
lock=threading.Lock()
cache={}
jobs={}
cancelled=set()
jobs_lock=threading.Lock()
work=tempfile.TemporaryDirectory(prefix='continuum-')

@app.get('/')
def home():return FileResponse(ROOT/'Studio.html',headers={'Cache-Control':'no-store','X-Frame-Options':'SAMEORIGIN'})

@app.get('/page')
def page():return FileResponse(ROOT/'CONTINUUM.html',headers={'Cache-Control':'no-store'})

@app.get('/sample.jpg')
def sample():return FileResponse(ROOT/'bus.jpg')

@app.get('/sample-video/{filename}')
def sample_video(filename:str):
    allowed={'sample_original.mp4','sample_processed.mp4','sample_tracks.csv','sample_summary.json'}
    if filename not in allowed: raise HTTPException(404)
    path=ROOT/'samples'/filename
    if not path.is_file(): raise HTTPException(404)
    media='video/mp4' if filename.endswith('.mp4') else ('text/csv' if filename.endswith('.csv') else 'application/json')
    return FileResponse(path,media_type=media)


@app.get('/available')
def available():return [name for name,f in FILES.items() if (WEIGHTS_DIR/f).is_file()]

@app.get('/results')
def results():
    import csv
    out={}
    for name in ['test.csv','tracking.csv','tuning.csv','sizes.csv']:
        f=ROOT/'results'/name
        if f.is_file():
            with f.open(newline='') as stream:out[name]=list(csv.DictReader(stream))
    provenance=ROOT/'results/assets.json'
    if provenance.is_file():out['assets.json']=json.loads(provenance.read_text())
    return out

def infer_array(name,device,image,conf,size=640):
    import torch
    from models import Detector
    automatic=device!='cpu'
    if automatic:
        device='cuda:0' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() and name.startswith('YOLO') else 'cpu')
    path=WEIGHTS_DIR/FILES[name]
    def predict(target):
        key=(name,target)
        if key not in cache:
            # Keep active detectors warm when several pages use different models.
            for old in list(cache):
                if old[0]==name:del cache[old]
            verify(path)
            cache[key]=Detector(path,target)
        return cache[key](image,size)
    with lock:
        try:dets=predict(device)
        except (RuntimeError,NotImplementedError):
            if not automatic or device=='cpu':raise
            cache.clear()
            device='cpu'
            dets=predict(device)
    return dets[dets[:,4]>=conf].tolist(),device

def infer(name,device,data,conf,size=640):
    import cv2,numpy as np
    image=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
    if image is None:raise ValueError('Cannot decode camera frame')
    return infer_array(name,device,image,conf,size)

def settings(req):
    if req['name'] not in available():raise ValueError('Weight file unavailable. Refresh the page.')
    if req['method'] not in ['Skip','Hold','Velocity','Kalman','Display','M1','Repeat','Blend']:raise ValueError('Unknown estimator')
    if req['method'] in ['M1','Repeat','Blend'] and 'burst' not in req:raise ValueError('Choose a live estimator')
    if req['device'] not in ['auto','cpu']:raise ValueError('Unknown device')
    conf=float(req['conf'])
    size=int(req.get('size',640))
    if not 0<=conf<=1 or size not in [320,416,640,960]:raise ValueError('Invalid inference settings')
    return conf,size

@app.post('/test-detector')
async def test_detector(request:Request,name:str,device:str,size:int=640):
    if not same_origin(request):
        raise HTTPException(403,'Local origin required')
    if name not in available() or device not in ['auto','cpu'] or size not in [320,416,640,960]:
        raise HTTPException(400,'Choose a valid detector.')
    def check():
        import cv2,numpy as np,base64
        path=ROOT/'bus.jpg'
        im=cv2.imread(str(path))
        if im is None:
            raise ValueError("Cannot read bus.jpg")
        start=time.perf_counter()
        boxes,hardware=infer_array(name,device,im,.25,size)
        for x,y,X,Y,conf in boxes:
            cv2.rectangle(im,(int(x),int(y)),(int(X),int(Y)),(70,245,150),3)
            cv2.putText(im,f'person {conf:.2f}',(int(x),max(18,int(y)-8)),0,.7,(70,245,150),2)
        ok,jpg=cv2.imencode('.jpg',im)
        if not ok:raise ValueError('Sample image encoding failed')
        return dict(count=len(boxes),device=hardware,seconds=time.perf_counter()-start,jpeg=base64.b64encode(jpg.tobytes()).decode())
    try:return await asyncio.to_thread(check)
    except Exception as exc:raise HTTPException(500,str(exc)[:220])

@app.websocket('/frames')
async def frames(ws:WebSocket):
    if not same_origin(ws):
        await ws.close()
        return
    await ws.accept()
    tracker=Recovery()
    device='—'
    last=-1
    try:
        while True:
            req=await ws.receive_json()
            data=await ws.receive_bytes()
            conf,size=settings(req)
            t=int(req['t'])
            if t<=last:raise ValueError('Frame index must increase')
            last=t
            if data:
                d,device=await asyncio.to_thread(infer,req['name'],req['device'],data,min(.1,conf*.4),size)
            else:d=None
            packet=tracker.step(d,req['method'],conf)
            await ws.send_json(dict(**packet,device=device))
    except WebSocketDisconnect:pass
    except Exception as exc:
        try:await ws.send_json({'error':str(exc)[:200]+' · Try CPU or check the weights and dependencies.'})
        except RuntimeError:pass

@app.websocket('/online')
async def online(ws:WebSocket):
    if not same_origin(ws):
        await ws.close()
        return
    await ws.accept()
    feed=None
    try:
        req=await ws.receive_json()
        if req.get('authorized') is not True:
            raise ValueError('Confirm that you have permission to process this camera.')
        feed=RemoteFeed(req['url'])
        tracker=Recovery()
        previous=0
        t=0
        device='—'
        while True:
            req=await ws.receive_json()
            preview=req.get('name','')==''
            if not preview:
                conf,size=settings(req)
            previous,img=await asyncio.to_thread(feed.next,previous)
            lost=bool(req.get('lost')) and t>0
            if lost:
                packet=tracker.step(None,req['method'],conf) if not preview else dict(tracks=[])
                img=img.copy()
                img[:]=18
            else:
                if not preview:
                    d,device=await asyncio.to_thread(infer_array,req['name'],req['device'],img,min(.1,conf*.4),size)
                    packet=tracker.step(d,req['method'],conf)
                else:packet=dict(tracks=[])
            import cv2,base64
            ok,jpeg=cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,85])
            if not ok:raise RuntimeError('Could not encode stream frame.')
            await ws.send_json(dict(**packet,device=device,preview=preview,jpeg=base64.b64encode(jpeg.tobytes()).decode('ascii'),lost=lost))
            t+=1
    except WebSocketDisconnect:pass
    except Exception as exc:
        try:await ws.send_json(dict(error=str(exc)[:180]))
        except RuntimeError:pass
    finally:
        if feed:feed.close()

@app.post('/video')
async def video(request:Request,name:str,device:str,conf:float,loss:int,method:str,size:int=640,burst:float=0,offset:int=35,seed:int=447,live:bool=False,keep:str=""):
    if not same_origin(request):
        raise HTTPException(403,'Local origin required')
    options=dict(name=name,device=device,conf=conf,loss=loss,method=method,size=size,burst=burst,offset=offset,seed=seed)
    try:
        settings(options)
        if burst not in (0,.1,.25,.5,1) or seed not in (447,448,449) or not 0<=offset<=100 or not 0<=loss<=50:raise ValueError('Invalid loss rate')
    except ValueError as e:raise HTTPException(400,str(e))
    with jobs_lock:
        if any(j['state'] in ['uploading','scanning','running','encoding'] for j in jobs.values()):raise HTTPException(409,'Another video is processing.')
        for job in list(jobs)[:-2]:
            if job!=keep and jobs[job]['state'] in ['done','error']:
                shutil.rmtree(Path(work.name)/job,ignore_errors=True)
                del jobs[job]
                cancelled.discard(job)
        job=uuid.uuid4().hex
        jobs[job]={'state':'uploading'}
    folder=Path(work.name)/job
    folder.mkdir()
    src=folder/'input.mp4'
    received=0
    try:
        with src.open('wb') as stream:
            async for part in request.stream():
                received+=len(part)
                if HOST and received > 128*1024**2:
                    raise HTTPException(413,'Team uploads are limited to 128 MiB. Use a shorter clip.')
                if len(part)>shutil.disk_usage(folder).free:raise HTTPException(507,'Insufficient free disk space for this upload.')
                stream.write(part)
        if not received:raise HTTPException(400,'Empty video')
    except BaseException:
        jobs[job]={'state':'error','error':'Upload failed'}
        shutil.rmtree(folder,ignore_errors=True)
        raise
    if live:options['live_preview']=True
    def update(data):
        if job in cancelled and data['state']!='error':raise RuntimeError('Processing cancelled.')
        jobs[job]=data
    def run():
        try:process(src,folder,options,infer_array,update)
        except Exception as e:
            shutil.rmtree(folder,ignore_errors=True)
            update(dict(state='error',error=str(e)[:250]))
        finally:src.unlink(missing_ok=True)
    update(dict(state='running',done=0,total=0))
    threading.Thread(target=run,daemon=True).start()
    return {'job':job}

@app.post('/video/{job}/cancel')
def cancel(job:str,request:Request):
    if not same_origin(request):
        raise HTTPException(403,'Local origin required')
    if job not in jobs:raise HTTPException(404)
    if jobs[job]['state'] in ('scanning','running','encoding'):cancelled.add(job)
    return {'ok':True}

@app.get('/video/{job}')
async def status(job:str,after:int=-1):
    # One latest frame per job. Slow clients never hold up detection.
    for _ in range(25):
        item=jobs.get(job)
        if item is None:raise HTTPException(404,'Job expired')
        if after<0 or item['state']!='running' or item['done']>after:return item
        await asyncio.sleep(.025)
    return {k:v for k,v in item.items() if k!='preview'}

@app.get('/video/{job}/{file}')
def export(job:str,file:str):
    if job not in jobs or jobs[job]['state']!='done' or file not in ['result.mp4','clean.mp4','tracks.csv','summary.json']:raise HTTPException(404)
    return FileResponse(Path(work.name)/job/file,filename=file,content_disposition_type='inline' if file in ['result.mp4','clean.mp4'] else 'attachment')

if __name__=='__main__':
    import uvicorn,webbrowser,socket
    print('Using model weights from:',WEIGHTS_DIR,flush=True)
    for filename in FILES.values():
        verify(WEIGHTS_DIR/filename)
        print(filename,"verified",flush=True)
    with socket.socket() as probe:
        if probe.connect_ex(('127.0.0.1',8765))==0:
            raise SystemExit('Port 8765 is already in use. Stop the previous local server with Ctrl+C and restart.')
    if HOST:
        print('Ready for Tailscale Serve at https://'+HOST+'. Start tailscale serve 8765 in another terminal.',flush=True)
    else:
        print('CONTINUUM is opening at http://127.0.0.1:8765. Keep this window open.',flush=True)
        threading.Timer(1.5,lambda:webbrowser.open('http://127.0.0.1:8765/')).start()
    uvicorn.run(app,host='127.0.0.1',port=8765,ws_max_size=4*1024*1024,proxy_headers=False)
