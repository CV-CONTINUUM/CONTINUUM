# How we decided when to hide a prediction

[Walkthrough](../00_Start_here.ipynb) · [Notebook index](notebooks.md) · [Evidence tables](../results/history/README.md)

We started by asking how to fill a gap in a video. That question led to a second one. If the tracker can keep drawing a box, how long should someone watching the screen trust it?

We used MOT17 cameras 02, 05, 10 and 11 for training and the moving camera 13 for development. We kept cameras 04 and 09 out of those decisions. This account groups related experiments by the questions they answered. All numbers come from saved runs.

## 1. What did the first working demo prove?

[Our pilot](../notebooks/01_pilot/01a_feasibility.ipynb) sampled [300 frames with 5,025 pedestrian boxes](../results/history/pilot_checks.csv). On a separate pass through 60 intact frames, ByteTrack produced 339 tracked boxes with 14 distinct predicted IDs. We then marked frames 24–35 as missing. At 25 frames per second the 12 missing images represented 0.48 seconds. The two available frames, 23 and 36, were 0.52 seconds apart.

That showed we could remove images without losing the clock. We still had to find out whether the detector could locate people on another camera, and whether a track ID would survive a gap.

### The loss curve looked encouraging

SSDLite was one of our first two detectors. We trained it on 800 frames and checked two sets of images it had never seen. Only one set came from familiar cameras.

| SSDLite V0 | Before training | Epoch 1 | Epoch 5 |
|---|---:|---:|---:|
| Training loss | — | 3.36 | 1.77 |
| AP50 on other frames from the training cameras | 29.17% | 35.94% | 42.25% |
| AP50 on camera 13 | 9.69% | 6.46% | 4.64% |

![For V0, AP50 on familiar cameras rose from 29.17% to 42.25% as AP50 on camera 13 fell from 9.69% to 4.64%.](history/transfer.png)

AP50 measures detection quality at an overlap threshold of 0.50. Lower training loss went together with better detection on familiar cameras and worse detection on camera 13.

We checked the transfer of pretrained weights, corrected a metric setting and tried four training variants. Every variant finished below its starting AP50 on camera 13. Even the run with all 2,991 training frames and augmentation ended at 4.00%. But when we left camera 11 out of training and evaluated there, AP50 rose slightly. The evidence was specific to the split.

We kept SSDLite as a pilot. For the formal comparison we trained YOLO26m and Faster R-CNN, each with its own pretrained reference. [The SSDLite diagnostics](history/ssdlite.md) include the invalid metric run, the corrected controls and the original code.

## 2. Why carry a model forward after a disappointing run?

First we checked the labels. Adding two annotation classes supplied 2,866 more positive boxes, but YOLO11n AP50 dropped from 43.81% to 38.09% on the same validation targets. We retained marked pedestrians as the target. [Label policy](../notebooks/01_pilot/01b_label_policy.ipynb)

The [early three-model comparison](history/yolo.md) favoured YOLO26m. Our [four-model screen](../notebooks/01_pilot/01c_pretrained_screen.ipynb) included nano and small models only. It provisionally selected YOLO26s. We added both medium models in the [six-model training comparison](../notebooks/01_pilot/01d_architecture_screen.ipynb). **All six scored lower on camera 13 after five epochs on the 997-frame subset.**

| AP50 on camera 13 | Pretrained | After five epochs |
|---|---:|---:|
| YOLO26s | 60.93% | 51.17% |
| YOLO26m | 65.69% | 57.91% |

YOLO26m still beat the trained YOLO26s by 6.73 percentage points (pp) using unrounded scores. Its mean time for epochs 2–5 was 1.44 times as long, and it passed the four-batch memory check at 960 px. It was the [only qualifying challenger](../results/history/01d/full_ranking.csv). Whether fine-tuning would actually help was still an open question. [All pilot scores](../results/history/pilot_detection.csv)

## 3. Which model was best for which job?

For the formal detector comparison we used **AP50–95**, which averages detection quality over ten overlap thresholds. These scores belong to a different experiment from the AP50 pilot.

| Configuration | Pretrained AP50–95 | Best trained AP50–95 in the initial grid |
|---|---:|---:|
| [YOLO26m at 960 pixels](../notebooks/02_detection/02A_yolo_grid.ipynb) | 37.84% | 41.41% · Y3, epoch 1 |
| [Faster R-CNN with MobileNetV3](../notebooks/02_detection/02B_faster_rcnn_grid.ipynb) | 13.47% | 11.73% · F3, epoch 1 |

The [full YOLO grid](../results/history/README.md#02a-source-map) changed several things from 01d. We used all 2,991 training frames instead of 997, trained for ten epochs instead of five, lowered the learning rates and started bias warm-up at 0 rather than 0.1. Y2 supplied Y3’s rate. Y3 started again from COCO weights. At 960 px Y3 gained 3.57 pp over Z960. Increasing the input size alone had already raised pretrained AP50–95 by 4.70 pp.

[The transferred Faster R-CNN head](../results/history/README.md#02b-source-map) scored 13.48% before training. F3 led the trained runs but finished 1.74 pp below the original COCO model. It used the lowest rate we tried and peaked at the earliest measured epoch. The grid leaves open whether a lower rate or a shorter schedule would help.

We kept F3 in the final detector table to represent the second trained family. Both grids used the same 750 validation images and scorer. The input sizes, backbones and training budgets differed. Each YOLO run made 501 updates and each Faster R-CNN run made 14,953. [Detector scores](../results/validation_detection.csv) · [Updates by session](../results/history/grid_sessions.csv)

### Why Y3 remained the primary detector

We fixed Y3 for tracking before expanding the detection grid in 02A.2. Y3 had the highest intact-video HOTA among the original candidates. HOTA rewards both finding people and keeping their identities consistent.

[Completing the six-run grid](../notebooks/02_detection/02A_2_learning_rates.ipynb) put the lowest rate we tried, 0.00001, first at both input sizes. At 960 px, Y5 peaked at **41.54%** AP50–95 in epoch 2, just 0.13 pp above Y3’s peak. The bigger difference came later. From epoch 2 to 10, Y5 lost 0.30 pp and Y3 lost 1.95 pp. [Rate comparisons](../results/history/02A_2/grid.csv)

We used Y5 and Y3 as controls for [20 further configurations](../notebooks/02_detection/02A_3_yolo_screen.ipynb). Freezing the first five blocks and adding Mosaic gave the largest peak gain over each control. Y11 led the [138 eligible checkpoints](../results/secondary_screen.csv) at epoch 2 with **41.96%**. [Eleven configurations](../results/history/02A_3/eligible_peaks.csv) edged past Y3, all within 0.55 pp. Only ten look higher after rounding because Y8 led by just 0.00247 pp.

The top ten peaks fit within half a point. Choosing the maximum on one camera can overstate the lead. At epoch 2, Y11 scored 41.96%, 41.89% and 41.93% for seeds 447, 448 and 449. We [repeated only Y11 and Y12](../results/history/02A_3/fixed_epoch_repeats.csv), so we cannot estimate the variation in the Y5–Y3 gap. The original tracking choice stayed fixed.

| Tracking on camera 13, scores out of 100 | Y3 | Y11 |
|---|---:|---:|
| Detection accuracy | 38.05 | 39.60 |
| Association accuracy | 41.40 | 40.40 |
| HOTA | 39.46 | 39.77 |

Y11 scored higher on detection accuracy and lower on association accuracy. Its small HOTA lead qualified it for a [secondary comparison](../notebooks/03_tracking/03_3_secondary_detector.ipynb). Across the [four camera folds](../results/camera_folds.csv), each detector led twice at the chosen epochs. Comparing equal epochs also reversed the mean ranking as training progressed. We kept Y3 as the primary tracking detector. [Tracking scores](../results/history/tracking_selection.csv)

## 4. Did more training help?

Three checks changed how we read the learning curves.

**Which camera?** At equal epochs, Y3 led the [four-camera mean](../results/history/fold_epochs.csv) by 2.30 pp after one epoch and 0.91 pp after two. Y11 led by 0.45 pp after five and 0.70 pp after ten. From epoch 2 to 10, Y3 lost 1.95 pp on camera 13 but gained 0.08 pp across the folds. Y11 gained 1.68 pp across the folds. Camera 10’s Y11 fit [resumed at epoch 3](../results/history/02A_5/sessions.csv). A stopping point chosen on camera 13 may transfer poorly. [Per-camera comparisons](02A_5/fold_epochs.png)

**How many updates?** At the original selection epochs, the full set led the quarter set by 1.68 pp for Y3 and 1.67 pp for Y11. At ten epochs the order reversed for both. With the quarter set at 126 optimizer updates and the full set at 127, the quarter set trailed by just 0.09 pp for Y3 and 0.12 pp for Y11. The smaller run had completed its learning-rate schedule while the full run was near the start. The full-data scores came from earlier sessions. These comparisons cannot separate frame count from training duration. [Y3](../notebooks/02_data/02C_y3_size_curve.ipynb) · [Y11](../notebooks/02_data/02C_2_y11_size_curve.ipynb) · [Update comparison](02A_4/updates.png)

**What kind of data?** A [separate three-epoch study](../notebooks/02_data/02A_4_mot20_scaling.ipynb) used the same nested MOT17 frames. The half set led the full set by 1.01 pp. Adding all MOT20 training footage to the full set raised small-person AP50 by 3.26 pp, while overall AP50 fell 2.07 pp and AP50–95 fell 8.90 pp. The mixed run took 695 updates against 174. Source, density and training budget changed together. [Scores](../results/history/scaling.csv) · [Metric changes](02A_4/mixed_changes.png)

## 5. When does a predicted position stop being useful?

We hid six bursts per gap pattern on camera 13. We tested three patterns and four durations. Each method received the same surviving frames. F1 balances precision and recall, so it rewards finding people as well as placing boxes correctly.

| One-second gap on camera 13 | Gap precision | Gap recall | Gap F1 |
|---|---:|---:|---:|
| B0 · Leave the gap empty | — | 0.00% | 0.00% |
| B1 · Continue at the last measured velocity | 41.43% | 21.35% | 28.13% |
| B2 · Predict with the Kalman tracker | 39.65% | 22.48% | 28.69% |
| M1 · Interpolate between matching track IDs | 66.34% | 9.70% | 16.88% |

M1 had high precision, but required a future frame and missed most people in the gap. B2 could work immediately. Across one-second gaps, fewer than half its scored predictions matched a labelled person. We decided to test which predictions to display. [All durations](../results/history/recovery_13.csv)

We required observations in the two frames before the interruption, allowed at most six missing steps and limited projected travel to a quarter of the last box height. We also tried measuring speed from the Kalman state. In a [separate check](../results/history/speed_check.csv), that alternative displayed 169 extra boxes during the one-second conditions and lost 8.88 pp of precision. We retained the speed estimate from the last two observations.

Counting raised a different problem. At one second the average error on camera 13 was 6.54 people for the last observed count, 6.81 for the raw B2 count and 6.47 even with uninterrupted video at the same timestamps. A person could already be missing from the count before the camera cut out. We separated **last observed count** from **positions we can still show**. [Counting results](../results/history/counting_13.csv)

## 6. Why leave out the strongest offline result?

[RIFE](../notebooks/03_validation_only/03_2_rife_controls.ipynb) synthesizes intermediate images using both ends of the gap. We ran the detector on those images. We also tried repeating the last image and blending both endpoints to see how much a simpler method could recover.

| Gap F1 on camera 13 | 0.08 s | 0.24 s | 0.48 s | 1.00 s |
|---|---:|---:|---:|---:|
| M1 | 55.55% | 46.32% | 29.87% | 16.88% |
| Repeat | 55.87% | 37.92% | 27.85% | 17.58% |
| Blend | 55.03% | 43.77% | 32.49% | 23.56% |
| RIFE | 66.85% | 65.11% | 56.74% | 41.12% |

RIFE led all 36 comparisons across duration, pattern and alternative method in both runs. The largest change in mean F1 at any duration was 0.052 pp. At one second its precision fell to 57.67% versus 66.34% for M1. Average identity switches rose from 142 to about 230. Recovering more positions came at a cost. [Original scores](../results/validation_rife.csv) · [Paired scores](../results/history/rife_replay.csv)

**The replay stopped twice for different reasons.** The first reader passed the same run identifier to both archives. It stopped at a metadata assertion. We then checked each archive with its own identifier and read 2,430 detection arrays per run.

The second check found a real mismatch before tracking. All 810 RIFE arrays differed. Repeat and Blend matched exactly. We had required exact agreement for inclusion in the held-out run. We kept the result on camera 13 and excluded RIFE from cameras 04 and 09. The numerical cause is unresolved. [Mismatch counts](../results/replay_check.csv) · [Diagnostic notebook](../notebooks/03_validation_only/03_2B_replay_diagnosis.ipynb)

## 7. What survived the final test?

Before opening the two static cameras we fixed the models, display rule and comparisons. The main question was whether the precision gain would be positive on **both** cameras. To account for the advantage of showing early predictions, we matched the reference to the time distribution of the displayed boxes.

| One-second gaps | Camera 13 · development | Camera 04 · test | Camera 09 · test |
|---|---:|---:|---:|
| Gain over the time-matched reference | +6.84 pp | +0.47 pp | +0.52 pp |

The direction held, but the gain shrank considerably. On 13, one gap pattern gave +16.01 pp. On 04 and 09, pattern 448 gave a small loss on both. The bootstrap interval started near zero on 04 and included zero on 09. [Validation patterns](../results/history/time_matching_13.csv) · [Test patterns and intervals](../results/test_precision.csv)

![Precision gains by mask on cameras 04 and 09. Pattern 448 lost precision on both cameras.](history/patterns.png)

The six-frame cutoff accounted for most of the precision improvement. Compared with that simple cutoff alone, the additional checks gained 0.47 pp on 04 and 0.54 pp on 09. Coverage was 19.83% and 19.82% of emitted B2 boxes. Recall over all labelled positions in the gaps was 11.25% and 13.15%, respectively. The last count and B2 differed by less than 0.1 person in mean absolute error on both cameras. [Display policies](../results/test_display.csv) · [Count errors](../results/test_counts.csv)

Y11 led detection on both test cameras. Y3 led intact tracking by a small margin. B2 gave the highest gap F1, while M1 gave the highest sequence HOTA among repair methods and required a later observation. [Detection](../results/test_detection.csv) · [Intact tracking](../results/test_tracking.csv) · [Recovery](../results/test_recovery.csv)

When the display rule hides a box, we have stopped trusting the position. We have no new evidence that the person left.
