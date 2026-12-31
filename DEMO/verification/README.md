# Prototype checks, 28 December 2026

The measurements here were produced by automated checks on a Linux x86-64 CPU environment, with an AMD EPYC 9V74 virtual CPU, Python 3.12, PyTorch 2.9.1+cpu, torchvision 0.24.1+cpu, OpenCV headless 5.1, Ultralytics 8.4.241 and Chromium 158. The test environment had an existing Python runtime and separately installed CPU packages. An installation from a clean student laptop was not tested.

The three weight SHA-256 digests matched the supplied inventory. check_models.py found four, four and three people on bus.jpg using Y3, Y11 and F3. See cpu_measurement.json for warm CPU timings. No accuracy claim follows from a count on an unlabeled image.

To reproduce the timing check on a deterministic input, run this command in the demo directory if FFmpeg is installed.

    ffmpeg -loop 1 -i bus.jpg -vf scale=432:576 -frames:v 40 -r 30 -pix_fmt yuv420p sample.mp4

In Uploads choose Y3, CPU, 960, 0.25, one second, 35% offset, Display rule. The automated browser test used Automatic on a CPU machine. Frames 5 to 34 were hidden. The 40-frame export retained all positions in the timeline. Of 120 raw gap estimates, 24 were shown and 96 withheld. The held count remained four throughout. The synchronized comparison at missing step nine displayed four raw boxes and zero filtered boxes. The H.264 export had 40 frames. The CSV and JSON files here come from that run. This is a repeated still with a simulated loss. The processing rate is unsuitable for estimating a normal camera’s speed.

The scripted crossing reached step six with four displayed tracks and five raw tracks. At step seven none were shown. The last count stayed five. Chromium loaded and advanced a virtual webcam and exercised the local export, replay and comparison controls. The preview also worked directly from a file, including at a 390-pixel viewport.

Tracking and filter unit checks passed. The server contract and private-mode access checks used simulated headers and requests. The desktop launchers, real webcams, external streams, cross-device HTTPS transport, physical laptop performance and new local footage require separate checks. No public service was launched.
