# CONTINUUM

**Pedestrian tracking and counting when a camera loses video**

Lama Fathi Emran and Ayah Mohammad Batayneh

AI447 Computer Vision · Jordan University of Science and Technology  
First semester 2026/2027 · Instructor Dr. Abdullah Al-Amaren

A camera shows seven pedestrian tracks. The video cuts out for one second. When it returns, the tracker shows three. Did four people leave?

CONTINUUM studies what an operator can still tell from interrupted video. It tracks people on available frames, briefly shows eligible estimates, then hides uncertain positions. The last observed count can remain on screen, labelled as potentially out of date. The same question arises on streets, in stations and in shops. We evaluated the system on MOT17 and used a separate campus recording to demonstrate the interface.

[Open Studio online](https://huggingface.co/spaces/AyaBataineh/continuum-demo) · [Run Studio locally](DEMO/README.md#run-studio-on-your-computer) · [Explore the notebook](00_Start_here.ipynb) · [Find an experiment](docs/notebooks.md) · [Inspect the results](results/README.md)

## Try the crossing

Open the [Hugging Face Space](https://huggingface.co/spaces/AyaBataineh/continuum-demo) and choose **Simulation**. To try the same illustration offline, extract the repository ZIP and open `DEMO/CONTINUUM.html` in a desktop browser. The scripted crossing uses no detector.

1. Press **Step through the cut**. At the sixth missing frame, four amber boxes remain. The last observed count is five.
2. Press **Advance one frame**. All positions disappear. The count still reads five.
3. Choose **Reveal people**, then **Restore the video**. The illustration can reveal its scripted positions. A real tracker has no such view of a missing frame.

## Submission package and model files

The AI447 upload limit is 20 MB. The course package therefore contains the technical report (Word), `README.txt`, and the source code: the notebooks, saved results and the Studio application code. The three trained model files (about 503 MB) and two sample videos (about 218 MB) are stored with Git LFS in this repository, under `DEMO/weights` and `DEMO/samples`. A backup copy of the three model files is on Google Drive: https://drive.google.com/drive/folders/1n5s5DhuiSsLMucZ6Mf_b6Bq2t98smPSQ?usp=sharing. The hosted application needs none of these files.

## Run Studio on a new photo or video

| Where to run | What you need | Where inference runs |
|---|---|---|
| [Hosted Studio](https://huggingface.co/spaces/AyaBataineh/continuum-demo) | Browser and internet. Use only material you can share with a remote service. | Hugging Face |
| [Local Studio](DEMO/README.md) | Python 3.12, the application and the three checkpoint files | Your computer |
| Offline illustration | Open `DEMO/CONTINUUM.html` directly | No inference |

For local installation, install [Git](https://git-scm.com/downloads) and [Git LFS](https://git-lfs.com/), then run the commands below in a terminal. If you have already cloned the repository, run `git lfs install` and `git lfs pull` in that clone. A GitHub source ZIP may contain small pointers in place of the trained weights and sample videos.

```bash
git lfs install
git clone https://github.com/CV-CONTINUUM/CONTINUUM.git
cd CONTINUUM
git lfs pull
cd DEMO
```

Check the [file sizes](DEMO/README.md#check-the-download), then launch `start_windows.bat` on Windows, `bash start_mac.command` on macOS or `bash start_linux.sh` on Linux. The first run installs dependencies. Keep the terminal open and visit [Studio on this computer](http://127.0.0.1:8765/).

In **Upload**, choose a JPG or PNG and press **Analyse photo**, or choose a short MP4 or WebM and press **Analyse video**. To inspect a one-second interruption, follow the [video walkthrough](DEMO/README.md#analyse-a-new-video). Save the MP4, CSV and JSON before you close Studio. A saved replay shows a past run. Analysing a newly selected file exercises the detector.

## Why Studio has three model choices

We trained **26 YOLO26m configurations and three Faster R-CNN configurations** in the main comparison. Each ran for ten epochs. We checked validation performance after epochs 1, 2, 3, 5, 7 and 10. A checkpoint stores the weights at one stage of training. AP50–95 summarises detection performance across ten thresholds for overlap with a labelled box. Higher values indicate better detection.

| Checkpoint | Architecture | Selected epoch | Validation AP50–95 | Role |
|---|---|---:|---:|---|
| Y3 | YOLO26m | 1 | 41.41% | Primary tracker input, selected before the expanded search |
| Y11 | YOLO26m | 2 | 41.96% | Highest validation detection score and secondary tracking check |
| F3 | Faster R-CNN | 1 | 11.73% | Best trained configuration in its family |

Y3 and Y11 share the same architecture. Y11 froze five early blocks, used Mosaic and started at a lower learning rate. F3 scored below its pretrained reference of 13.47%. [Training curves](results/learning_curves.csv) · [Selection history](docs/experiment_history.md#why-y3-remained-the-primary-detector)

## How we got here

SSDLite improved on familiar cameras and lost accuracy on the moving validation camera. Later, RIFE gave us the strongest offline recovery scores on the validation camera, but detector outputs changed on replay. That failed our exact-replay check, so we excluded RIFE from the held-out evaluation.

[Read the decisions, failed checks and follow-up experiments](docs/experiment_history.md) · [Inspect the original pilot code and scores](docs/history/ssdlite.md)

## Run the walkthrough

1. Open [00_Start_here.ipynb](00_Start_here.ipynb). The saved outputs are visible directly in a notebook viewer.
2. To try the example, open that file in Jupyter or upload it to Colab, select a CPU session and run all its cells. Only this overview is self-contained. No model downloads, account-specific paths or training are involved.
3. In a working copy of the first code cell, change the speed from 5 to 2 pixels per frame. Watch which check first hides the position. The last count stays visible in both cases.

With Python 3.10 or later, you can also check the repository from its root directory, without installing third-party packages.

```bash
python scripts/check_results.py
```

On Windows, use `py -3.12 scripts/check_results.py` if that is how you launch Python. The script checks code fingerprints, the two review settings, detection totals, the early detector trials, the RIFE replay, validation selection, time-matched gains and count differences. It reads saved tables and notebook source without running inference. The [bootstrap intervals](results/test_precision.csv) are saved results. The script checks the pooled gains without recomputing those intervals.

## What the tracker shows

| State | Information available | Display |
|---|---|---|
| Observed | A current frame and associated detection | A solid box with a track ID |
| Estimated | A missing frame and enough recent motion evidence | A dashed box for an eligible prediction |
| Unavailable | Too little history, too much projected travel or more than six missing steps | No position for that track. The last count can remain visible. |

The tracker uses a Kalman prediction during the gap. We show a predicted box only if the track was observed in both frames immediately before the interruption, at most six steps have elapsed and projected displacement is at most one quarter of the most recent box height. At 30 fps, six steps last 0.20 seconds. A missing box does not establish that a person left.

## What the experiments showed

We used one copy of each selected MOT17 video. Cameras 02, 05, 10 and 11 supplied training data. Camera 13 guided development. Cameras 04 and 09 were held back for a single internal test. Both test cameras were static.

![Precision gain and block bootstrap intervals for the two test scenes](docs/precision.svg)

For one-second gaps, the rule increased precision by **0.47 percentage points on camera 04** and **0.52 on camera 09** against a reference that gives each missing step the same weight as the displayed estimates. The lower interval limit on 04 was almost zero, and the interval on 09 included zero. Stopping early accounted for most of the improvement. The displayed boxes matched just 11.25% and 13.15% of labelled pedestrian appearances across the gaps, respectively. This trade-off limits what the display can tell an operator.

During one-second gaps, the [mean absolute count error](results/test_counts.csv) differed by less than 0.1 person between holding the last count and using raw tracker predictions on both cameras. At the same timestamps on camera 04, the intact tracker had a slightly higher mean absolute error (16.27 people) than holding the last count (15.98). On 09, the intact tracker had the lowest error. The ordering changed with the scene.

### Detection on intact frames

AP50–95 in percent, from [the saved Table 4 rows](results/test_detection.csv).

| Configuration | MOT17-04 | MOT17-09 | Pooled |
|---|---:|---:|---:|
| YOLO26m · Y11, epoch 2 | 55.80 | 63.08 | 56.47 |
| Faster R-CNN · F3, epoch 1 | 20.67 | 45.54 | 23.36 |
| YOLO26m · Y3, epoch 1 | 55.64 | 62.21 | 56.21 |
| Pretrained YOLO26m · Z960 | 50.34 | 52.62 | 49.39 |

Y11 led the validation detector search. We selected Y3 for tracking earlier. It scored slightly higher on HOTA, which measures detection and identity association together, on both intact test videos. F3 led the trained Faster R-CNN configurations but scored below its pretrained reference on validation. The experiment compares fitted configurations with different backbones and input sizes. The pooled AP uses a joint ranking, with 47,557 of the 52,882 labels coming from camera 04.

## Repository scope

This research release contains 19 source notebooks, a self-contained walkthrough and aggregate results. [The notebook guide](docs/notebooks.md) distinguishes CPU checks, Colab training, optional studies and completed evaluations. The original 04 and 04B tests are finished. Their source copies open in check mode.

The [Studio directory](DEMO/) includes the interface, server and sample files. Git LFS stores the three model checkpoints and two sample videos. The research dataset and private run records are separate. The [source map](docs/notebook_sources.csv) records which source was used for each notebook.

See [methods and credits](docs/methods.md) for dataset links, software, limitations and AI assistance.

## Course review and citation

This copy is prepared for AI447 course review. The authors have not applied an open-source licence to their original code or a public reuse licence to their original text and figures. Third-party materials retain their own terms. This repository does not redistribute MOT17 or MOT20 images or annotations.

**Suggested citation**

L. F. Emran and A. M. Batayneh, “CONTINUUM: Pedestrian tracking and counting when a camera loses video,” AI447 Computer Vision course project, Jordan University of Science and Technology, 2026.
