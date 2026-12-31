"""Simulate Tailscale Serve locally. No tunnel or external connection."""
import os
os.environ['CONTINUUM_TEAM_HOST']='demo.project.ts.net'
os.environ['CONTINUUM_TEAM_USERS']='alice@example.org'
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
import server

origin = "https://demo.project.ts.net"
client = TestClient(server.app, base_url=origin)
auth = {'Tailscale-User-Login':'alice@example.org','Origin':origin}
assert client.get('/available').status_code == 403
assert client.get('/available',headers={'Tailscale-User-Login':'eve@example.org'}).status_code==403
assert client.get('/available',headers=auth).json()==list(server.FILES)
assert client.get('/available',headers={**auth,'Host':'elsewhere.ts.net'}).status_code!=200
assert client.get('/',headers=auth).headers['cache-control']=='private, no-store'
assert client.post('/test-detector',headers={**auth,'Origin':'https://other.example'},params=dict(name=list(server.FILES)[0],device='cpu')).status_code==403
for path,headers in [('/online',auth),('/frames',{}),('/frames',{**auth,'Origin':'http://demo.project.ts.net'})]:
    try:
        with client.websocket_connect('wss://demo.project.ts.net'+path,headers=headers):
            raise AssertionError('Refusal expected')
    except WebSocketDisconnect:
        pass
server.infer=lambda *args: ([[0,0,20,80,.9]],'test')
with client.websocket_connect('wss://demo.project.ts.net/frames',headers=auth) as ws:
    for i in range(10):
        ws.send_json(dict(name=list(server.FILES)[0],device='cpu',method='Display',conf=.25,t=i))
        ws.send_bytes(b'x' if i<3 else b'')
        res=ws.receive_json()
        assert len(res['tracks'])==int(i<9) and res['held']==1
print('Team host, identity, origin, direct-feed restrictions and simulated WebSocket passed.')
