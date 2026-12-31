# CONTINUUM

**Pedestrian tracking and counting when a camera loses video**

Lama Fathi Emran and Ayah Mohammad Batayneh

AI447 Computer Vision · Jordan University of Science and Technology  
First semester 2026/2027 · Instructor Dr. Abdullah Al-Amaren

When a camera goes dark, how long should a tracker keep drawing boxes around people? We removed short stretches of pedestrian video, kept the original clock running and checked predicted positions against the hidden annotations.

[Open the guided walkthrough](00_Start_here.ipynb) · [Follow the experiment history](docs/experiment_history.md) · [Find an experiment](docs/notebooks.md) · [Read the results](results/README.md)

## How we got here

In a controlled run, SSDLite improved on familiar cameras and lost accuracy on the moving validation camera. Later, synthesizing the missing images gave us our strongest offline recovery scores, but the detector outputs changed on replay. Both results shaped what we tested.

[Read the decisions, failed checks and follow-up experiments](docs/experiment_history.md) · [Inspect the original pilot code and scores](docs/history/ssdlite.md)

## Run the walkthrough

1. Open [00_Start_here.ipynb](00_Start_here.ipynb). The saved outputs are visible directly in a notebook viewer.
2. To try the example, open that file in Jupyter or upload it to Colab, select a CPU session and run all its cells. Only this overview is self-contained. No model downloads, account-specific paths or training are involved.
3. In the first cell, change the speed from 5 to 2 pixels per frame. Watch which check first hides the position. The last count stays visible in both cases.

With Python 3.10 or later, you can also check the repository from its root directory, without installing third-party packages.

```bash
python scripts/check_results.py
```

On Windows, use `py -3.12 scripts/check_results.py` if that is how you launch Python. The script checks code fingerprints, the two review settings, detection totals, the early detector trials, the RIFE replay, validation selection, time-matched gains and count differences. It reads saved tables and notebook source without running inference. The [bootstrap intervals](results/test_precision.csv) are saved results. This script checks the pooled gains and does not recompute the intervals.

## What the tracker shows

| State | Information available | Display |
|---|---|---|
| Observed | A current frame and associated detection | A solid box with a track ID |
| Estimated | A missing frame and enough recent motion evidence | A dashed box for an eligible prediction |
| Unavailable | Too little history, too much projected travel or more than six missing steps | No position for that track. The last count can remain visible. |

The tracker uses a Kalman prediction during the gap. We show a predicted box only if the track was observed in both preceding frames, at most six steps have elapsed and projected displacement is at most one quarter of the most recent box height. At 30 fps, six steps last 0.20 seconds. A missing box does not establish that a person left.

## What the experiments showed

We used one copy of each selected MOT17 video. Cameras 02, 05, 10 and 11 supplied training data. Camera 13 guided development. Cameras 04 and 09 were held back for a single internal test. Both test cameras were static.

![Precision gain and block bootstrap intervals for the two test scenes](docs/precision.svg)

The rule increased precision by **0.47 and 0.52 percentage points** against the time-matched reference. The lower interval limit on 04 was almost zero, and the interval on 09 included zero. Stopping early accounted for most of the improvement. The displayed boxes matched just 11.25% and 13.15% of labelled pedestrian appearances across the gaps. This trade-off limits what the display can tell an operator.

During one-second gaps, the [mean absolute count error](results/test_counts.csv) differed by less than 0.1 person between holding the last count and using raw tracker predictions on both cameras. At the same timestamps on camera 04, the intact tracker had a slightly higher mean absolute error (16.27 people) than holding the last count (15.98). On 09, the intact tracker had the lowest error. The ordering changed with the scene.

### Detection on intact frames

AP50–95 in percent, from [the saved Table 4 rows](results/test_detection.csv).

| Configuration | MOT17-04 | MOT17-09 | Pooled |
|---|---:|---:|---:|
| YOLO26m · Y11, epoch 2 | 55.80 | 63.08 | 56.47 |
| Faster R-CNN · F3, epoch 1 | 20.67 | 45.54 | 23.36 |
| YOLO26m · Y3, epoch 1 | 55.64 | 62.21 | 56.21 |
| Pretrained YOLO26m · Z960 | 50.34 | 52.62 | 49.39 |

Y11 led the validation detector search. Y3 was fixed as the primary tracking detector earlier and had slightly higher intact tracking HOTA on both test cameras. F3 led the trained Faster R-CNN configurations but scored below its pretrained reference on validation. The experiment compares fitted configurations with different backbones and input sizes. The pooled AP uses a joint ranking, with 47,557 of the 52,882 labels coming from camera 04.

## Repository scope

This research release contains 19 source notebooks, a self-contained walkthrough and aggregate results. [The notebook guide](docs/notebooks.md) distinguishes CPU checks, Colab training, optional studies and completed evaluations. The original 04 and 04B tests are finished. Their source copies open in check mode.

This repository excludes private run records, model weights, raw data, campus footage and the separately packaged Studio application. Checkpoint files and the interface are part of the separate project distribution. The [source map](docs/notebook_sources.csv) records which source was used for each notebook.

See [methods and credits](docs/methods.md) for dataset links, software, limitations and AI assistance.

## Course review and citation

This copy is prepared for AI447 course review. The authors have not applied an open-source licence to their original code or a public reuse licence to their original text and figures. Third-party materials retain their own terms. This repository does not redistribute MOT17 or MOT20 images or annotations.

**Suggested citation**

L. F. Emran and A. M. Batayneh, “CONTINUUM: Pedestrian tracking and counting when a camera loses video,” AI447 Computer Vision course project, Jordan University of Science and Technology, 2026.
