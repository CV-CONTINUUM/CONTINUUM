# Studio v6.1 playback checks

In Chromium we recorded the scripted crossing frame by frame. One Play action continued through 32 observed frames, 25 consecutive missing frames and at least six more observed frames. The picture returned without user input. On the sixth missing frame the last count was five and four estimates were visible. One frame later no box remained and the last count was still five.

We compared the simulation's exported data rows from continuous playback with the step-by-step guide. They matched from the start through the first returning frame. We also tested pause and resume, slow playback, entering the guide mid-play, manual stepping, reduced motion, the reveal overlay and a reset. These tests used the standalone HTML and a local browser test service. The physical webcam, real model inference and Windows launcher were outside this playback check.

The files changed since Studio v6 are CONTINUUM.html, START_HERE.txt, README.md, VERIFICATION.md and the package checksum list. All three checkpoints, Python files and launchers match the previous version byte for byte.

## Earlier Studio v6 checks

The browser walkthrough was tested in Chromium, including desktop and phone widths, keyboard selection, reduced motion, the offline tab restriction, the visible frame strip, exported PNG and CSV controls, and the four stages of the example. Revealing the walkers at missing frames six and seven left the image used for export, tracker history, CSV rows, positions, last count, timeline and frame number unchanged.

Checks of uploads, webcam controls, detector selection, side-by-side comparison, replay and the permission check used a test service, simulated detector replies, a generated video and a virtual webcam. They do not establish real device performance. The Windows launcher, physical webcam, live network streams and trained-model inference still need a presentation-laptop rehearsal. The Python files, launchers and all three model checkpoints are identical to Studio v5.

## Reported numbers

The interface uses saved measurements, independent of new input. Archive checksums were verified against 401 entries for Notebook 04 and nine for Notebook 04B. The table uses the AP50_95 column of table4.csv for each camera and the pooled split. The two 30-frame curves were checked against pooled Y3 offsets. Counts use count_headline.csv. Detector inference and AP calculation were not repeated.

For cameras 04 and 09 respectively, the percentages of correct boxes among all scored predictions were 91.19% and 88.97% over frames 1–6, 72.90% and 43.42% over frames 25–30, and 69.98% and 41.98% at frame 30 alone. The full rule improved precision by 0.47 and 0.54 percentage points relative to showing the first six frames. The predeclared comparison used a time-matched reference and gave 0.47 and 0.52 points. The rule retained about one fifth of the scored estimates.

- primary_locked_review.zip — 495f41c786d9610bad73761e513a114f0bf8b9675fc282b1d25bedda6a6df6cc
- 04B_table4_review.zip — f895268530046f1d2986dbe6e446e061c5bf0aa68d658c5032f571e2ed72b2d1

## Earlier Studio v5 interface checks

Chromium tests exercised the four guided stages, Play, manual interruptions, individual selection, PNG and CSV controls, an uploaded photo, video replay, comparison views, the camera timing options, a background stop and the permission check for live feeds. They also opened the study and overlap panels, switched themes and checked phone and laptop widths. The scripted example retained four estimates at missing frame six and none at seven, with a last count of five in both cases.

These UI tests used a virtual camera, a generated test clip and a simulated local service. They did not retest the Python detectors, a physical camera, a remote stream or the Windows installation. The model files, Python code and launchers match the v4 checksums. The interface keeps the v4 motion algorithm. The earlier verification notes follow.

## Earlier Studio build with Motion assist v4

The Windows launcher, YOLO and Faster R-CNN photo comparisons and physical webcam were used on a Windows laptop during development. An earlier webcam preview lost boxes during quick movement and sometimes jittered while the subject was still. Motion assist v4 adds local matching and stabilizes the preview at rest. The detector and gap rule remain unchanged.

The v4 package passed local checks of all three checkpoint hashes and synthetic tracking cases. Chromium checks used a virtual camera and simulated detector responses for the interruption, motion, stale overlay, view switching, restart and export controls. These interface tests do not establish real camera performance or accuracy on new footage. A run on a local walking clip remains a separate demonstration.

The following earlier test records describe their original test environments. Model scores and experimental settings are documented separately in the report.

## CONTINUUM detector verification

Only these exported checkpoints are enabled. All matched the Drive inventory MD5 values, the export SHA-256 values and the recorded byte counts. Y11 and F3 also matched their respective run records. A deliberately incorrect Y3 file was rejected in a separate verification test.

| Detector | Export selection | Sample detections |
| --- | --- | --- |
| YOLO26m Y3 (default) | epoch0.pt, first epoch | 4 |
| YOLO26m Y11 | selected.pt, retained epoch 2 | 4 |
| Faster R-CNN F3 | epoch_01.pth, epoch 1 | 3 |

The two YOLO checkpoints report pretrained initialization and subsequent training on the person class. F3 contains a two-class head (background and person) and the training record lists 2,991 images and 1,496 optimizer steps. The F3 loader builds the network with both model and backbone weights disabled before strictly loading the project state. No stock detector is bundled or fetched. These are project checkpoints, with no claim of training from scratch.

To repeat the sample check after setup, run `.venv/bin/python check_models.py` from this folder. The test uses CPU, bus.jpg, confidence 0.25, YOLO at 960 and F3 at 640/1024. Counts are smoke checks, not validation accuracy.

Chromium on Linux tested the simulation, photo comparison, a 16-frame MP4 with a five-frame interruption, CSV retrieval, paired video playback and a virtual webcam. Physical cameras, macOS acceleration and external streams were not tested.

## SHA-256
    97bd9aa6839731b5f7cd9734de1a990c9171e8633fe6de748961b57033d5b6d3  weights/F3.pth
    087125e5fe56dfc3ca16b6214f6865f5c3bb0b8af2c987d6669893adadf42fb6  weights/Y11.pt
    652fe4cb14f694d90f325fe5c963364b90851f0138c46ac87c8d9604bb597854  weights/Y3.pt

## Studio v2 checks

A 210,790,428-byte MP4 with 935 frames passed through the local upload endpoint with a controlled detector returning one box. Both MP4 exports contained 935 frames. ByteTrack counted one ID across 905 observations and 30 Kalman estimates. A separate 16-frame clip used the actual Y3 model with a five-frame gap. It produced three distinct IDs across 33 observations and 15 estimates.

## Live preview

Chromium with CPU inference and Y3 displayed IDs before the analysis finished. The test selected a person during processing and verified that the 16-frame replay had three distinct IDs, 15 Kalman estimates and working MP4, CSV and JSON links. It also checked M1 replay and cancellation.

## Page persistence

Chromium tests used a local MP4 with project detectors and two simulated capture sources. Switching pages preserved the simulation frame, completed the upload analysis, kept both captures advancing, retained paused playback after a detector change, continued playing video while away, and retained the main replay during a two-model comparison. Both background Stop controls released their streams. Real macOS camera hardware, screen-sharing prompts and external feed availability were not tested.
