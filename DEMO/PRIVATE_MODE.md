# Optional access from a second computer

The normal launcher runs locally. This version also supports a private Tailscale Serve connection to one trusted host. The second device needs an allowed Tailscale login and a browser. The host still runs all three detectors. No online service or public link has been set up for you.

1. Set up both devices in the same trusted tailnet with permission to reach the host on HTTPS. Enable Tailscale HTTPS as required. Use a host you control. You need its full Tailscale DNS name ending in .ts.net and the exact user logins. Consult https://tailscale.com/docs/features/tailscale-serve for setup and identity headers.
2. Run the local launcher on the host once, verify the photo and close it with Ctrl+C. From the extracted folder, run `.venv\Scripts\python.exe team.py` on Windows or `.venv/bin/python team.py` on macOS or Linux. Enter that hostname and the exact comma-separated Tailscale logins allowed to use the demo.
3. In another terminal on the host, run `tailscale serve 8765`. Keep both terminals open. On the second device, open the printed private HTTPS address. Confirm **Private team · 3 detectors** and first try the bundled photo. If access fails, check the host, assigned login and permissions. Keep the app on loopback. Do not use a public tunnel or a bare port forward.
4. Stop Serve with Ctrl+C before stopping team.py. Use the local launcher again when rehearsing alone. Local and private modes are separate.

This option relies on Tailscale Serve adding the authenticated identity header. Use only that proxy, a trusted host and untagged user clients that supply an identity. This is a shared workspace for the team, with one upload at a time and no per-person isolation of job outputs. Captures and uploads are sent to the host. Direct server-side camera URLs are disabled in private mode. Remote uploads are limited to 128 MiB. The access and socket rules have automated tests. A real two-device connection still needs a rehearsal.

