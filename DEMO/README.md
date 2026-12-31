# CONTINUUM Studio

**Pedestrian detection, tracking and counting during video interruptions**

Lama Fathi Emran and Ayah Mohammad Batayneh  
AI447 Computer Vision, Jordan University of Science and Technology

[Open the hosted application](https://huggingface.co/spaces/AyaBataineh/continuum-demo) · [Return to the project](../README.md) · [See the research results](../results/README.md)

## Choose how to run

- **Quick demonstration.** Open the Hugging Face Space and choose **Simulation**. The application runs on a remote server. Use the built-in examples or material you have permission to process there. A status label inside Studio can say “Local” even on the Space. Check the browser address to tell where you are running.
- **New or private footage.** Start the local application below. Use the loopback address on your own computer. The default launcher runs inference there. CPU inference works, though a short video can take several minutes.
- **Offline illustration.** Open `CONTINUUM.html` directly from an extracted folder. The guided crossing and study results work without Python. Real detector analysis requires a running server.

## Run Studio on your computer

### Obtain the files

The AI447 upload limit is 20 MB, so the course package contains the report, the READMEs and the source code, but not the model files or sample videos (about 720 MB). They are stored with Git LFS in the project repository, https://github.com/CV-CONTINUUM/CONTINUUM, with a backup copy of the three model files on Google Drive: https://drive.google.com/drive/folders/1n5s5DhuiSsLMucZ6Mf_b6Bq2t98smPSQ?usp=sharing. If you downloaded the weights by hand from either place, put `Y3.pt`, `Y11.pt` and `F3.pth` in `DEMO/weights` and the two sample videos in `DEMO/samples`, then continue to **Check the download**. Otherwise clone the repository as shown next, which places every file correctly.

To clone from GitHub, install [Git](https://git-scm.com/downloads) and [Git LFS](https://git-lfs.com/). Open a terminal in the parent folder where you want the project and run the following commands.

```bash
git lfs install
git clone https://github.com/CV-CONTINUUM/CONTINUUM.git
cd CONTINUUM
git lfs pull
cd DEMO
```

If you already cloned the project in GitHub Desktop, fetch and pull the latest changes. Choose **Repository → Open in Terminal** or the shell option shown on your system. Run `git lfs install` and `git lfs pull` in that clone, then open `DEMO`. An extracted source ZIP has no Git history, so use a clone for these commands.

### Check the download

Keep the subfolders and filenames intact. The launchers, `Studio.html`, `CONTINUUM.html`, `bus.jpg`, Python files and `requirements.txt` belong beside `server.py`.

| Relative path inside DEMO | Expected bytes | Purpose |
|---|---:|---|
| `weights/Y3.pt` | 218,554,159 | Primary tracking detector |
| `weights/Y11.pt` | 208,716,140 | Alternative YOLO detector |
| `weights/F3.pth` | 76,020,849 | Faster R-CNN detector |
| `samples/sample_original.mp4` | 184,375,654 | Original video for a new analysis |
| `samples/sample_processed.mp4` | 34,057,210 | Precomputed replay |

A file of about 130 bytes is a Git LFS pointer. Fetch the full files from GitHub (`git lfs pull`, or the **Download** button on each file) or from the Drive copy before launching. If GitHub reports a bandwidth or quota error, use the Drive copy. Studio verifies all three model files at startup. The replay also needs `samples/sample_tracks.csv` and `samples/sample_summary.json`.

### Start the server

1. Install [Python 3.12](https://www.python.org/downloads/) with pip. On Windows include the Python launcher and verify `py -3.12 --version`. On macOS or Linux check `python3.12 --version`. Linux also needs Python's virtual environment support.
2. Allow several gigabytes of free space and stay online for the first installation. Open the folder containing `server.py` and use the launcher for your system.

| System | Launch from DEMO |
|---|---|
| Windows | Double-click `start_windows.bat`. |
| macOS | Open Terminal here and run `bash start_mac.command`. |
| Linux | Open a terminal here and run `bash start_linux.sh`. |

3. The launcher creates `.venv`, installs [the dependencies](requirements.txt) and starts the server. These include PyTorch, Torchvision, Ultralytics, OpenCV, FastAPI and video encoding support. Leave the terminal open.
4. Open [Studio on this computer](http://127.0.0.1:8765/) if needed. Choose **Upload** and check for **Local · 3 detectors**. Use **Try the sample photo** as a quick check or follow the steps below.
5. Save your results before leaving. Stop any live source, then press **Ctrl+C** in the terminal to stop the server.

## Follow the guided crossing

Choose **Simulation** from the project overview. Press **Play** for the complete interruption, or use **Step through the cut** to inspect it.

| Action | Expected behaviour |
|---|---|
| Step through the cut | At missing frame 6, four amber boxes remain. Walker 3 has exceeded the motion limit. |
| Advance one frame | At frame 7, all estimates expire. The last observed count is still five. |
| Reveal people | The script draws the hidden walkers separately. The tracker receives no additional observation. |
| Restore the video | Observations resume. **Reset** returns to the start. |

The script runs at 25 fps, so six steps last 0.24 s. Both held-out MOT17 scenes run at 30 fps, making six steps 0.20 s. **Study results** opens the measured results. The crossing itself uses no detector.

## Analyse a new video

1. Choose **Upload → Choose a file**. Select an MP4 or WebM. Start with a 4–8 second H.264 MP4 showing walking pedestrians. Keep a copy of the original for comparison.
2. Select **YOLO26m · Y3**. In **Settings** choose **Automatic**, **960 · study**, confidence **0.25**, **Burst · 1.00 s**, burst position **35%** and **Short estimates · B2 display rule**.
3. Press **Done**, then **Analyse video**. Wait for scanning, processing and encoding to finish. Use **Cancel** to stop the job.
4. Choose **Find gap**, then **Next frame** or **¼ speed**. Inspect the last observation, the first six missing steps, step seven and the return of the picture. A track may disappear early. With the display rule selected, no position should survive step seven. The held count may be stale.
5. Save the outputs below. To compare two policies, open **Compare models**, select **Compare all estimates with filtered estimates** and choose **Compare side by side**. Inspect both views at the same timestamp.

| Control | Output |
|---|---|
| Download MP4 | Annotated video, resized to at most 960 pixels on the longer side, without audio |
| Download CSV | `tracks.csv` with frame, time, interruption status, track ID, box coordinates, source, raw count, last observed count and gap step. A frame can have several rows. |
| Run summary | `summary.json` with settings, device, processed frame count, timing, missing frames and reasons for withholding estimates |

**Watch saved sample video** plays a previous run. Its [CSV](samples/sample_tracks.csv) contains 58 estimates in the first six of 24 missing frames. The remaining 18 have no displayed positions. For a fresh run, use **Upload** to choose `samples/sample_original.mp4` or your own shorter clip. The full sample lasts about a minute and can take an hour or more on a CPU, so use a 4–8 second clip for a first test. This also works if the sample shortcut opens a preview without starting analysis.

## Try the other inputs

- **Photograph.** Choose **Upload**, select a JPG or PNG, select a detector and press **Analyse photo**. Inspect the boxes and count. **Compare models → Compare side by side** runs two choices on the same photo. Different counts alone cannot establish which one is more accurate.
- **Webcam.** Choose **Webcam**, Y3, **320 · speed**, confidence 0.25 and **No frame loss**. Press **Start webcam** and allow camera access. Try walking, stopping and turning. **Stop webcam** releases the camera.
- **Live feed.** In the local application, choose **Live feed** and share a permitted browser tab or connect to an authorised, supported camera stream. Confirm permission and press **Start feed**. Stop the feed and screen sharing when finished. A real disconnection can stop capture. **Interrupt** simulates missing observations.

### Read the webcam correctly

**Motion assist** uses image motion to smooth the preview. Its blue dashed estimates can briefly persist after the detector misses someone. **Last boxes** displays the latest completed result over the current picture. **Matched frames** displays each result on the exact image that produced it. Use that view to assess placement. **Detector FPS** measures completed samples. A smooth camera preview can conceal processing delay.

### Choose a model and a recovery method

Y3 and Y11 are YOLO26m checkpoints trained with different settings. Y3 was fixed for primary tracking before the extended search. Y11 led validation AP50–95. F3 is Faster R-CNN with a MobileNetV3 Large backbone and a feature pyramid. It uses a 640-pixel short side with a 1,024-pixel cap. The YOLO size control applies only to YOLO.

| Method | Behaviour during a gap |
|---|---|
| B0 | Leave positions empty. |
| B1 | Extend the last measured velocity. |
| B2, all predictions | Show the motion model's estimates before display filtering. |
| B2, short estimates | Require two consecutive observations immediately before the gap. Allow at most six steps and projected travel of at most one quarter of the last box height. |
| M1 | Wait for the next observed frame and interpolate matching track IDs during replay. |
| Freeze, Repeat and Blend | Freeze keeps boxes fixed. Repeat and Blend use substitute images for offline uploads. The study's Hold baseline keeps only a count. |

Green indicates an observation, dashed amber a gap estimate and red a selected track. An absent box gives no evidence that a person left. IDs can change after occlusion. Distinct IDs can overcount people. The simulator, saved replay and new uploads serve different purposes. Formal scores came from the [evaluation notebooks](../docs/notebooks.md) using Supervision ByteTrack and TrackEval. Studio uses Ultralytics ByteTrack. Its preview smoothing was outside the formal study.

## Troubleshooting and checks

- **No model choices.** Check the server address and the five file sizes above. A failed checkpoint verification requires the original weights. A renamed pointer still fails.
- **Server already running.** Stop the previous session with Ctrl+C and reopen the intended launcher. The local address uses port 8765.
- **Video does not load.** Try a short H.264 MP4. If the large sample is slow to load, use a smaller file through **Upload**. Save exports before closing the server. Temporary jobs can expire.
- **Slow processing.** Stop other analyses, use a shorter clip or reduce the YOLO size. Record any setting change when comparing timings. The JSON end-to-end rate includes encoding and excludes upload time.
- **Camera unavailable.** Stop other camera applications, check browser permissions and use the local launcher.

After installation, run the model check from this directory with `.venv\Scripts\python.exe check_models.py` on Windows or `.venv/bin/python check_models.py` on macOS and Linux. It runs the included photograph through each detector on CPU. The photo has changed since the [earlier verification](VERIFICATION.md). On the current photo a CPU check at confidence 0.25 returned 12 detections for Y3, 13 for Y11 and 12 for F3. These are example outputs on an unlabelled image.

For additional checks, the same interpreter can run `check.py`, `check_recovery.py` and `check_display.py`. See [prototype measurements](verification/README.md) and [optional private access](PRIVATE_MODE.md). The interface includes DM Sans under the SIL Open Font License. Its copyright and licence appear in `CONTINUUM.html`.
