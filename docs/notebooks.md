# How to read the notebooks

[Overview](../00_Start_here.ipynb) · [Repository home](../README.md) · [Results](../results/README.md)

**For a first visit**, run the overview, read 02A and 02B for the models, then open 03 for the tracking comparison. Use 04 and 04B in their default CPU check modes to inspect the final evaluation. The remaining branches answer narrower questions. The numeric IDs are original experiment identifiers. They do not require you to execute every file in numerical order.

**To follow how the project developed**, start with [the experiment history](experiment_history.md). The [SSDLite diagnostics](history/ssdlite.md) extend 01a and the [early YOLO comparison](history/yolo.md) explains the scores that preceded 01d. These two records include the original experimental code as read-only excerpts. The [evidence index](../results/history/README.md) links to the saved numbers.

## Ways to use the repository

1. **Explore without training.** Run the standalone overview on Python 3.10+ or run `python scripts/check_results.py` from the repository root. Both are independent of the dataset.
2. **Inspect a method.** In a fresh Colab CPU session, upload one of 02C, 02C.2, 03, 03.2, 03.3, 04 v4 or 04B. Keep the supplied `plan` or `check` mode. Run all cells in that notebook only. Some setup cells install packages and require internet. These checks use no held-out frames. A successful check does not verify GPU inference.
3. **Study the training pipeline.** Use a separate copy of your own authorized data and an isolated workspace. GPU notebooks can train models, download weights, consume storage and write to Drive. Avoid running them alongside the original project folders. The primary experiment is closed.

## Notebook map

### Feasibility and early selection

| Notebook | Question | Environment |
|---|---|---|
| [01a · Feasibility on a small sample](../notebooks/01_pilot/01a_feasibility.ipynb) | Can we align pedestrian labels, run two small detectors, attach track IDs and remove part of a sequence? | Colab GPU |
| [01b · Which annotations count as people?](../notebooks/01_pilot/01b_label_policy.ipynb) | How do the results change when we include extra annotation classes in training? | Colab GPU |
| [01c · Should we keep YOLO11n?](../notebooks/01_pilot/01c_pretrained_screen.ipynb) | Which pretrained models met the accuracy, time and output requirements on camera 13? | Colab GPU |
| [01d · Should another model replace YOLO26s?](../notebooks/01_pilot/01d_architecture_screen.ipynb) | Which challenger met the accuracy, training time and memory requirements? | Colab GPU |

### Detector training

The final sections of 02A and 02B show the results and curves without a GPU. See the [YOLO source map](../results/history/README.md#02a-source-map), [Faster R-CNN source map](../results/history/README.md#02b-source-map) and [common evaluation and training budgets](../results/history/README.md#how-the-two-grids-connect).

| Notebook | Question | Environment |
|---|---|---|
| [02A · Train YOLO26m on the full split](../notebooks/02_detection/02A_yolo_grid.ipynb) | Which combination of image size and learning rate should we carry into tracking? | Colab GPU |
| [02B · Train Faster R-CNN with MobileNetV3 and FPN](../notebooks/02_detection/02B_faster_rcnn_grid.ipynb) | How do three learning rates compare with the original COCO model and the transferred two-class head? | Colab GPU |
| [02A.2 · Complete the two-resolution learning-rate grid](../notebooks/02_detection/02A_2_learning_rates.ipynb) | Does a lower starting learning rate help at both 640 and 960 pixels? | Colab GPU |
| [02A.3 · Screen additional settings and repeat the finalists](../notebooks/02_detection/02A_3_yolo_screen.ipynb) | How sensitive is the validation ranking to training settings and random seeds? | Colab CPU and GPU |

### Training data and camera transfer

| Notebook | Question | Environment |
|---|---|---|
| [02C · Vary the number of training frames for Y3](../notebooks/02_data/02C_y3_size_curve.ipynb) | How much does the original grid winner gain from adding neighbouring video frames? | CPU plan · Colab GPU for fitting |
| [02C.2 · Vary the number of training frames for Y11](../notebooks/02_data/02C_2_y11_size_curve.ipynb) | Does a quarter of the frames perform similarly after roughly the same number of optimizer updates? | CPU check · Colab GPU for fitting |
| [02A.4 · Test additional crowded training scenes](../notebooks/02_data/02A_4_mot20_scaling.ipynb) | Does adding a different source of crowd footage help on scene 13? | Colab GPU · optional |
| [02A.5 · Leave out one training camera at a time](../notebooks/02_data/02A_5_camera_folds.ipynb) | Does the difference between Y3 and Y11 remain consistent when the excluded camera changes? | Colab CPU and GPU · optional |

### Tracking on scene 13

| Notebook | Question | Environment |
|---|---|---|
| [03 · Follow pedestrians through missing frames](../notebooks/03_tracking/03_tracking_and_gaps.ipynb) | If the clock keeps moving while pictures disappear, which methods can still locate pedestrians? | CPU check · Colab CPU for validation |
| [03.1 · Separate headcounts from positions](../notebooks/03_tracking/03_1_counts_and_reliability.ipynb) | What does the last count tell us when the displayed boxes disappear? | Colab CPU |
| [03.3 · Check the secondary detector on intact video](../notebooks/03_tracking/03_3_secondary_detector.ipynb) | Did the strongest eligible detector by validation AP clear the predeclared tracking threshold? | CPU check |

### Optional interpolation study

| Notebook | Question | Environment |
|---|---|---|
| [03.2 · Compare interpolation with image controls](../notebooks/03_validation_only/03_2_rife_controls.ipynb) | How do interpolated frames compare with repeating or blending images and with track interpolation? | CPU check · optional GPU study |
| [03.2B · Locate differences between two RIFE runs](../notebooks/03_validation_only/03_2B_replay_diagnosis.ipynb) | At which stage do the original and replay outputs first disagree? | Colab CPU · historical diagnosis |

### Completed evaluation

| Notebook | Question | Environment |
|---|---|---|
| [04 v4 · Evaluate the one-second display rule](../notebooks/04_evaluation/04_tracking_v4.ipynb) | Are the boxes that remain visible more accurate than a reference matched to the same points in the gap? | CPU check only |
| [04B · Compare detection on intact test frames](../notebooks/04_evaluation/04B_detector_table.ipynb) | How do the two validation-selected configurations perform on each unseen camera? | CPU check only |

## How the experiments connect

**Training inputs.** The original Colab notebooks mount Google Drive. The expected archive is `MyDrive/CONTINUUM/MOT17.zip`. The introductory screens are optional background. 02A and 02B prepare the formal split themselves and can run independently. Their Colab setup cells specify dependencies. The YOLO grid uses Ultralytics 8.4.241. The tracking notebooks pin Supervision 0.26.1 and TrackEval 1.3.0. The 04B evaluator uses pycocotools 2.0.11. Do not install the Studio application dependencies over a research environment.

**Detection and tracking.** 02A exports `grid_review.zip` and `tracking_validation.zip`. 02B exports `faster_rcnn_review.zip` and `faster_rcnn_tracking_validation.zip`. A review ZIP contains summaries, while the tracking archive carries the detector outputs. The original 03 formal validation reads both tracking archives and scene 13 labels. 03.1 requires 03's complete condition folder. It cannot be reconstructed from a summary ZIP alone.

**The larger search.** [02A.2](../results/history/README.md#02a2-source-map) filled the grid with Y4–Y6. The recorded run used `INCLUDE_Y6=True`. [02A.3](../results/history/README.md#02a3-source-map) reads the completed `with_Y6` folder through `EXT_DIR`. The five passes were preparation, screening on two shards, the first merge, repeats on two shards and the final merge. Shards can run sequentially. The second merge adds repeat evidence while preserving the first ranking. [03.3](../notebooks/03_tracking/03_3_secondary_detector.ipynb) checked only the eligible leader for a secondary comparison. Y3 stayed primary.

**Frame count and transfer.** [02C](../results/history/README.md#02c-source-map) selected Y3 in the original grids and [02C.2](../results/history/README.md#02c2-source-map) used Y11 from the wider screen. Each imported the earlier full-data fit. [02A.4](../results/history/README.md#02a4-source-map) used exactly the same MOT17 subsets with a fresh three-epoch schedule, then added MOT20. [02A.5](../results/history/README.md#02a5-source-map) refit both settings across four camera folds. It requires the 02A grid and 02A.2 completed extension. The settings for Y11 are embedded. Shard 1 held out cameras 02 and 10 in turn. Shard 2 covered 05 and 11.

**RIFE.** 03.2 compares RIFE, image repetition, blending and track interpolation on 13. The original independent replay stopped at an archive identifier assertion. Comparing the correctly paired archives still produced a raw detection mismatch. 03.2B diagnoses the already generated archives. It does not launch the failed replay. Its inputs and the failed execution records stay private.

**Final evaluation.** 04 v4 used Y3, Z960 and Y11 for tracking and counting. 04B used cached pre-tracker outputs from that run and evaluated F3 separately for detection. The two public notebooks have the original check settings with the launch flags off. Keep these settings. The completed test outputs are in [results](../results/README.md). No new detector choices, retries or tests are needed.

## Source and verification notes

The [source map](notebook_sources.csv) records file hashes, code fingerprints and default changes. Each public notebook has new introductory text, cleaned metadata, empty output cells and stable cell IDs. The synthetic CPU checks in 03, 02C.2 and the plan in 02C replace the original compute modes in those copies. These are the only differences in code text compared with their selected sources. Settings in the full original execution records remain unchanged.

The fingerprint for a notebook is the SHA-256 of the UTF-8 bytes of Python's default `json.dumps` serialization of its ordered list of code cell strings. It excludes markdown, outputs and metadata. The 04 evaluation engine also has a separate fingerprint over 19 functions. Its value is `0136010e9d25e9cfef6cb4f93f5b120189952d764b53bd621a01bb70c02178ce`.

To regenerate the figure in the README, install Matplotlib in an isolated environment and run `python scripts/plot_precision.py`. Use `python scripts/plot_history.py` in the same environment to redraw the two experiment history charts. The ordinary checks do not need Matplotlib.
