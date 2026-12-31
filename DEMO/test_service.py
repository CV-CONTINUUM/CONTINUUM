"""Tests HTTP and websocket contracts without weights or torch."""
import time
from fastapi.testclient import TestClient
import server
c=TestClient(server.app,base_url='http://localhost')
assert c.get('/').status_code==200
assert list(server.FILES) == c.get('/available').json()
assert c.get('/results').status_code==200
real_infer_array=server.infer_array
server.available=lambda:['YOLO26m']
server.infer=lambda *a:([[1,2,20,30,.91]],'test')
with c.websocket_connect('ws://localhost/frames',headers={'origin':'http://localhost'}) as w:
    for i in range(3):
        w.send_json(dict(name='YOLO26m',device='auto',conf=.25,method='Velocity',t=i,size=416))
        w.send_bytes(b'frame' if i<2 else b'')
        r=w.receive_json()
        assert r['tracks'][0][0]==1 and (r['tracks'][0][2] is None)==(i==2)
def processor(src,folder,options,infer,update):
    assert src.read_bytes()==b'video'
    assert options['loss']==20
    for name in ['result.mp4','clean.mp4','tracks.csv','summary.json']:(folder/name).write_bytes(b'test')
    update(dict(state='done',done=10,total=10))
server.process=processor
params=dict(name='YOLO26m',device='cpu',conf=.25,loss=20,method='Velocity')
assert c.post('/video',params=params,content=b'video').status_code==403
r=c.post('/video',params=params,content=b'video',headers={'origin':'http://localhost'})
assert r.status_code==200,r.text
job=r.json()['job']
for _ in range(100):
    if c.get('/video/'+job).json()['state']=='done':break
    time.sleep(.01)
assert c.get('/video/'+job+'/result.mp4').content==b'test'
assert c.get('/video/'+job+'/clean.mp4').content==b'test'
assert c.get('/video/'+job+'/tracks.csv').content==b'test'
assert c.get('/video/'+job+'/other').status_code==404
print('Local API contracts passed (mock inference and export).')

from remote_feed import validate_url
assert validate_url('rtsp://example.local/cam')=='rtsp://example.local/cam'
try:validate_url('https://www.youtube.com/watch?v=ztXjQgNxi4o')
except ValueError:pass
else:raise AssertionError('YouTube watch page accepted as direct stream')
import types,sys,numpy as np
fakecv=types.SimpleNamespace(imencode=lambda *a:(True,np.array([1,2,3],dtype=np.uint8)),IMWRITE_JPEG_QUALITY=1)
sys.modules['cv2']=fakecv
closed=[]
class FakeFeed:
    def __init__(self,url):validate_url(url)
    def next(self,previous):return previous+1,np.zeros((2,3,3),np.uint8)
    def close(self):closed.append(True)
server.RemoteFeed=FakeFeed
server.infer_array=lambda *args:([[0,0,2,2,.9]],'test')
with c.websocket_connect('ws://localhost/online',headers={'origin':'http://localhost'}) as w:
    w.send_json({'url':'rtsp://example.local/stream','authorized':True})
    for i in range(2):
        w.send_json(dict(name='YOLO26m',device='cpu',conf=.25,method='Hold',size=640,lost=bool(i)))
        r=w.receive_json()
        assert r['lost']==bool(i) and r['tracks'][0][0]==1
assert closed
print('Online camera contract passed (mock stream).')

seen=[]
class FakeDetector:
    def __init__(self,path,device):seen.append((str(path),device))
    def __call__(self,image,size):return np.array([[0,0,2,2,.9],[0,0,1,1,.1]])
sys.modules['torch']=types.SimpleNamespace()
sys.modules['models']=types.SimpleNamespace(Detector=FakeDetector)
server.cache.clear()
dets,device=real_infer_array(next(iter(server.FILES)),'cpu',np.zeros((2,3,3)),.25,640)
assert len(dets)==1 and seen[0][0].endswith('weights/Y3.pt')
print('Y3 routing passed (mock detector).')
