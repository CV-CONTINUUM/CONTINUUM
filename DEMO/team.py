"""Interactive private-mode launcher. Never opens a port outside loopback."""
import os
import runpy
from pathlib import Path
if __name__ == '__main__':
    os.chdir(Path(__file__).resolve().parent)
    print('Private mode for Tailscale Serve. All invited operators share this session.')
    host=input('Device hostname from Tailscale (example.pc-name.ts.net) > ').strip().lower().removeprefix('https://').rstrip('/')
    users=input('Allowed Tailscale logins, separated by commas > ').strip()
    if not host or not users:
        raise SystemExit('No session started. Enter the device hostname and logins.')
    os.environ['CONTINUUM_TEAM_HOST']=host
    os.environ['CONTINUUM_TEAM_USERS']=users
    runpy.run_path('server.py',run_name='__main__')
