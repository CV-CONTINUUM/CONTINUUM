# CONTINUUM Studio v6.1

**Pedestrian tracking during video interruptions**  
AI447 Computer Vision · Lama Fathi Emran and Ayah Mohammad Batayneh

Studio lets you compare pedestrian detectors, interrupt a video and inspect which estimated positions remain visible. The local application includes the three trained checkpoints, the browser interface with Motion assist v4 and a sample photograph. The research notebooks and evaluation archives are separate.

## Start the local application

1. Extract the entire ZIP into a new folder. Both HTML files, the launchers and the weights folder must stay together. The crossing opens first.
2. Install Python 3.12 with pip. On Windows include the Python launcher, available as the `py` command. Keep an internet connection for the initial dependency installation and allow several gigabytes of free disk space.
3. Use the launcher for your system. It creates a project environment in `.venv`, installs `requirements.txt` when needed and starts the server.

| System | In the folder containing server.py |
| --- | --- |
| Windows | Double-click `start_windows.bat`. |
| macOS | In Terminal run `bash start_mac.command`. |
| Linux | In a terminal run `bash start_linux.sh`. |

4. Leave the terminal open. If the browser does not open, visit [Studio on this computer](http://127.0.0.1:8765). Choose **Webcam** and look for **Local · 3 detectors** and **Motion assist**. The camera starts when you press **Start webcam** and grant permission.
5. Stop live sources when finished. Download results you want to keep before closing the session. Press **Ctrl+C** in the terminal to shut the server down.

## First run

Press **Play** on the Simulation tab to watch the crossing. The picture cuts out once for 25 frames, one second of simulated time. The bar fills as the video runs through the interruption. The picture returns automatically. **Pause** stops on the current frame. **Resume** continues from there. **Reset** takes you back to the beginning. No detector runs on the illustration.

Choose **Step through the cut** to inspect the same scene frame by frame. The guide pauses at the sixth missing frame. Choose **Advance one frame** and then **Restore the video**. Use See, Estimate, Hide and Return to revisit a stage. With reduced motion enabled, **Step to cut** takes you to the paused frame. **Restart the guide** restores the original example.

For free play open **Settings**, choose an interruption and press **Play with these settings**. With a burst selected, press **Interrupt** once the walkers are moving. Select a box to follow a person, pause and step through the gap. Choose **Back to the guide** to restore the example. Recent frames appears under the video. Tracking details contains the PNG and CSV exports. **Study results** opens the saved camera results and a box matching exercise. The question mark opens help. The moon and sun switch themes.

| Tab | Input and action | What to look for |
| --- | --- | --- |
| Simulation | Select **Cut the video**, **Advance one frame**, then **Restore the video**. | Four estimated boxes remain at step six and none at seven. The last observed count stays at five. This scripted example uses no detector. |
| Upload | Use **Try a real photo** from Simulation or choose a JPG or PNG. For a new upload, press **Analyse photo**. | Compare Y11 and F3 at confidence 0.25 on the same image using **Compare models** and then **Compare side by side**. Counts alone cannot establish accuracy without labels. |
| Upload | Choose a short MP4 or WebM. H.264 MP4 is the preferred format. | Replay the tracks, inspect the gap and save the annotated video, per-frame records and run summary. |
| Webcam | Start with Y3, Automatic, 320 px, 0.25 confidence and **No frame loss**. | Try stopping, reversing direction and leaving the frame. Check the overlay against **Matched frames**. |
| Live feed | Use an authorized browser tab or a supported direct camera URL. | The local server processes frames. **Interrupt** simulates loss. A real connection failure can stop capture. |

## What the crossing shows

At missing frame 6, four orange boxes remain. The faster person, number 3, has exceeded the motion limit. At frame 7 the display hides every prediction. Choose **Reveal people** while the simulation is paused during a gap. It draws the scripted positions on a separate layer so you can see who is missing. The tracker, counts and exports stay unchanged. Use the person list below the player to select a box by keyboard.

The script gives each walker an identity. Real detections can miss people or assign a new track ID after a gap. Reported camera measurements come from separate experiments. The illustration runs at 25 fps, the two held-out cameras at 30 fps. Six frames therefore last 0.24 seconds in the animation and 0.20 seconds in those tests.

The findings below the player compare precision over the first six frames of one-second gaps with precision at the final missing frame. Both use all scored estimates before filtering. Open **Study results** for the curve, the precision comparisons, counting error and **Table 4**. The camera 13 section is a separate validation result.

## Test a new walking clip

Use a permitted 4–8 second clip with people moving through the middle of the recording. Keep the original on the laptop. Pause other jobs and stop the webcam before measuring speed.

1. In **Upload**, press **Choose a file** and select the clip. Choose **YOLO26m · Y3**. In **Settings** choose **Automatic**, **960 · study** and confidence **0.25**.
2. In **Settings**, select **Burst · 1.00 s**, **Burst position 35%** and **Short estimates · B2 display rule**. Click **Done**, then **Analyse video**. Wait for encoding to finish.
3. Click **Find gap**. Use **Next frame** or **¼ speed** to inspect the last observation, the first missing steps and the return of the video. Some tracks can disappear before the sixth missing step. No filtered position should remain at step seven. The displayed count is the last observation.
4. Save **Download MP4**, **Download CSV** and **Run summary** together. The JSON records the device, source rate, processing rate, elapsed time, lost frames and reasons for withholding boxes. CSV rows distinguish observations, estimates and unavailable positions.
5. Open **Compare models**. Select **Compare all estimates with filtered estimates**, then **Compare side by side**. Look at the same instant on both sides. Note a timestamp where the outputs differ and one limitation, for example a missed person or an ID change. If they look the same, record that outcome too.

The clip is a demonstration on new input. The held-out results in the report come from the evaluation notebooks. Keep any footage and exports containing identifiable people private unless you have permission to share them.

## Reading the webcam

Motion assist is optional preview smoothing. It was outside the reported experiment. It can keep an estimated box on screen briefly after a miss. Choose **Matched frames** to review each image with its own results. For a live feed, choose a browser tab you have permission to share or enter an authorised stream address. There are no preset streams.

| View | What is on screen |
| --- | --- |
| Motion assist | Blue dashed boxes marked EST use image motion between detector updates. Nearby matches take priority. During a pause, the box steadies and can adjust gradually if three detector updates agree. |
| Last boxes | The current camera view with the latest completed boxes. They may trail movement. |
| Matched frames | Each analyzed image with its own tracker output. Its cadence follows detector speed. |

**Detector FPS** counts completed samples. **Round trip** includes encoding, processing and returning the sample. The camera can display more images per second than the detector analyzes. **Frames lost** counts simulated loss.

Motion assist follows up to eight boxes. With one person and a strong visual match, an estimate can bridge one missed result even when the last detected count is zero. Weak matches, fast turns or occlusion can hide a box. A red box indicates selection. Check the EST label to distinguish an estimate. The webcam PNG and CSV use the analyzed samples. During simulated gaps the separate amber gap rule takes over.

## Troubleshooting

- If the real input tabs say you need the full app, launch the server and use its local address. Opening `CONTINUUM.html` directly provides an offline teaching view.
- If another copy is already using port 8765, close its terminal with Ctrl+C, launch this folder and refresh with Ctrl+F5.
- If startup cannot find Python on Windows, check `py -3.12 --version`. If a checkpoint fails verification, extract the original ZIP again.
- If the camera is busy, stop any other live source and check browser permission. For slow detection, try Y3 at 320 px. Use the recorded clip for frame-by-frame comparisons.
- If a file fails to decode, try a short H.264 MP4. Download outputs before switching devices or closing the server.
- Local operation requires no sharing service. See [optional private access](PRIVATE_MODE.md) only for a trusted second computer.

## What the controls mean

- **Display rule** applies the motion and six-step limits to Kalman estimates. It needs the two immediately preceding observed boxes. Multiply their center displacement by the missing step. Withhold the estimate if projected travel exceeds one quarter of the last height, or the step exceeds six. A still track can pass at step six. The rule never changes the tracker state. Live steps count processed samples. Six steps on a slow webcam can take longer than six frames of recorded video.
- **All predictions** shows the corresponding raw B2 estimates. **B1** extends velocity. **Freeze boxes** is an extra illustration. It freezes positions. The study’s **Hold** keeps only the last observed headcount. **B0** leaves the gap empty. The last observed count is independent of all these choices. **M1** interpolates matching endpoint IDs in replay. **Repeat** and **Blend** run the detector on substitute frames for uploads. RIFE was a separate validation experiment.
- **Distinct track IDs** can overcount people if an ID changes. Green marks an observation, dashed amber a gap estimate, dashed blue a webcam motion estimate and red the selected track. Focusing does not alter counts. A low number of displayed boxes does not mean the area has cleared.
- **Raw predictions** and **shown boxes** can differ only when a filter applies. The JSON export records how many were withheld for unavailable history, too much motion or the window ending. CSV coordinates refer to the rendered frame. Video analysis time excludes encoding. The JSON end-to-end rate includes encoding and excludes upload time. Simulated gaps skip the detector in B2, so reported throughput can rise when more frames are hidden.
- **Input modes** have independent sessions in one open tab. Background processing competes for compute time. Stop controls on other pages release the camera or tab share. Refreshing ends the browser session. Video jobs are temporary and older exports can expire.
- **Model defaults** are Y3 for tracking, Y11 as the validation AP leader and F3 as the strongest trained Faster R-CNN. F3 uses 640/1024. Automatic hardware selection tries CUDA and can try Apple MPS for YOLO. Select CPU if needed. Short clips are resized to at most 960 pixels on the long side and exported without audio. The tracking implementation is Ultralytics ByteTrack with a 90-step buffer. The research evaluation used a different tracker setup. The display rule is shared, but results from uploads must not replace the locked evaluation.
- **Results** are separate from uploads. The embedded 30-point curves use pooled Y3 offsets for 30-frame gaps from Notebook 04. The report contains the detection AP table from Notebook 04B.

## How the software fits together

Studio.html preserves independent pages. CONTINUUM.html draws the simulation and browser controls. server.py accepts local uploads and WebSocket frames. models.py loads only the verified checkpoints. recovery.py advances ByteTrack and display_rule.py filters the locations. video_job.py applies a mask, writes a row for every frame and exports the results. team_access.py restricts optional team access. A missing timestamp sends no observation. An observed frame with no people sends an empty detection list.

## Checks

Use the launcher’s Python. On Windows use .venv\Scripts\python.exe. On macOS or Linux use .venv/bin/python. Run each file separately from this folder.

- check.py, check_recovery.py and check_display.py check geometry, tracking, interpolation, eligibility and the motion boundary.
- check_models.py runs the supplied bus.jpg on all three checkpoints. measure.py runs two warm-ups and five timed detector calls per model with three CPU threads. The measurements in verification/ were made on a separate Linux machine. Repeat on the presentation computer.
- test_service.py and check_team.py exercise the HTTP and socket contracts with simulated data. Install the optional httpx test dependency first with the same Python and `-m pip install httpx`.

See VERIFICATION.md for the original project’s checks and verification/README.md for additional tests and limitations. The sample photo is the original Ultralytics bus.jpg supplied with the project. The interface embeds DM Sans under the SIL Open Font License. Its copyright and license are included in CONTINUUM.html.


## Project overview inside the Simulation

The Simulation page now begins with an interactive **What is CONTINUUM?** overview. It introduces the research question and six stages: video input, pedestrian detection, ByteTrack tracking, simulated frame loss, recovery methods, and the reliability-aware display decision. Select any stage to read its explanation. This educational section does not change the detector, tracker, recovery, or scoring code.

The guided crossing below remains an illustrative scripted simulation; it does not execute a detector. Real inference is available through the local application when the required checkpoints are present in `weights/`.

### Required model checkpoints

The review archive used to prepare this updated version did not contain model weights. To enable all real-inference detector choices, place the original verified files in `weights/`:

- `Y3.pt`
- `Y11.pt`
- `F3.pth`

The server validates their expected SHA-256 fingerprints before loading them. Do not rename, modify, or substitute checkpoints. Without these files, the offline Simulation and its project overview remain available, but real video inference cannot run.
MODEL WEIGHTS: Keep one complete weights folder (Y3.pt, Y11.pt, F3.pth) in any sibling CONTINUUM project folder. New releases automatically reuse it, so you do not need to copy the large model files into every update.
