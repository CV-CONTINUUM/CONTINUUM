"""Optional private team access. Only run on loopback behind Tailscale Serve."""
import os
import re
from starlette.datastructures import Headers
from starlette.responses import PlainTextResponse

HOST = os.environ.get('CONTINUUM_TEAM_HOST', '').strip().lower()
USERS = {v.strip().casefold() for v in os.environ.get('CONTINUUM_TEAM_USERS', '').split(',') if v.strip()}
if HOST or USERS:
    if not (USERS and re.fullmatch(r'[a-z0-9-]+(?:[.][a-z0-9-]+)+[.]ts[.]net', HOST)):
        raise RuntimeError('Team mode requires a *.ts.net host and an explicit login list. See README.md.')

def same_origin(request):
    host = request.headers.get('host', '').lower()
    expected = 'https://' + HOST if HOST else 'http://' + host
    return request.headers.get('origin') == expected

class TeamAccess:
    """In team mode all routes require the forwarded user, including media and sockets."""
    def __init__(self, app, host=HOST, users=USERS):
        self.app, self.host, self.users = app, host, users

    async def __call__(self, scope, receive, send):
        if self.host and scope['type'] in ('http', 'websocket'):
            headers = Headers(scope=scope)
            user = headers.get('tailscale-user-login', '').strip().casefold()
            if (headers.get('host','').lower() != self.host or user not in self.users
                    or scope['path'] == '/online'):
                if scope['type']=='websocket':
                    await send({'type':'websocket.close', 'code':1008})
                    return
                return await PlainTextResponse('Private demo. Check your team login.',403)(scope,receive,send)
            # No private uploads at shared or intermediate caches.
            original_send=send
            async def no_store(message):
                if message['type']=='http.response.start':
                    pairs=[p for p in message.get('headers',[]) if p[0].lower()!=b'cache-control']
                    message['headers']=pairs+[(b'cache-control',b'private, no-store'),(b'x-frame-options',b'SAMEORIGIN')]
                await original_send(message)
            return await self.app(scope,receive,no_store)
        return await self.app(scope,receive,send)
