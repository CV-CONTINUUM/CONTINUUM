# Experiment records and source maps

[Experiment history](../../docs/experiment_history.md) · [All results](../README.md) · [Source records](sources.csv)

Codes such as `N77` and `N60` identify original experiment records. Look up the `record_id` column in [sources.csv](sources.csv) to find the evidence and source cells for each one.

These tables contain aggregate values from recorded runs. AP, precision, recall, F1 and tracking scores are fractions. Columns ending in `_pp` are percentage-point differences. Epoch 0 is the starting model. Empty fields indicate an undefined or unmeasured value. The model tables preserve the precision available in each export.

## Early work

| Table | How to read it |
|---|---|
| [pilot_checks.csv](pilot_checks.csv) | N77. Environment, sample sizes, detector settings, observed track counts and the single pilot mask. The `code_cell` column counts code cells from one. |
| [pilot_detection.csv](pilot_detection.csv) | N77, N76, N78, N82, N80 and N60. Compare rows within each stage. In 01b, A and B are five-epoch YOLO11n fits. The early three-way comparison has its own evaluator. |
| [label_policy.csv](label_policy.csv) | N78. Positive box counts, raw and filtered AP, predictions set aside and elapsed times for YOLO11n. See the [01b source map](#01b-source-map). |
| [label_runtime.csv](label_runtime.csv) | N78. GPU and software versions. An empty version means the package was requested but the run did not print its version. |
| [benchmark_results.csv](benchmark_results.csv) | 01c. Original export with four checkpoint hashes, AP, speed, GPU memory, recalls and counts. See the [01c source map](#01c-source-map). |
| [screen_probes.csv](screen_probes.csv) | N80. Runtime flags, overlap checks and detection limits on four frames. |
| [screen_gates.csv](screen_gates.csv) | N80. Each candidate’s gains, time ratio and eligibility relative to YOLO11n. |
| [screen_decision.csv](screen_decision.csv) | N80. Hardware, validation sample, elapsed time and provisional selection. |
| [01d comparison](01d/comparison.csv) | N60. Six models scored before training and at epoch 5. The [source map](#01d-source-map) links to the timing, gates, memory probes, losses and protocol. |
| [ssdlite.csv](ssdlite.csv) | N76, cells 12, 15, 18 and 19. V0–V3 and full_augmented use 100 camera 13 frames. The other_frames columns use 100 separate frames from the training cameras. For omit_11 the main AP columns refer to camera 11. See the [controls and invalid metric trial](../../docs/history/ssdlite.md). |

### 01a source map

[01a](../../notebooks/01_pilot/01a_feasibility.ipynb) preserves the 11 code cells from N77. N76 includes the same pilot and adds the follow-up checks. The [record index](sources.csv) points to the cells used from each original notebook. The first column below counts every cell in the published notebook from one. The second counts only code in the original runs.

| Published cell | Record and code cell | Evidence |
|---|---|---|
| 4 | N77 · 2 | Runtime, camera split and seed |
| 8 | N77 · 4 | Sample counts, pedestrian boxes and camera frame rates |
| 13 and 15 | N77 · 7 and 8 | YOLO settings, SSDLite transfer and one-epoch scores |
| 17 | N77 · 9 | Intact clip length, predicted track IDs and row count |
| 19 | N77 · 10 | Mask, hidden indices and endpoints |
| 20 | N77 · 11 | Pilot report with both one-epoch scores |
| 21, closing comparison | N76 · 12 and 14 | SSDLite COCO reference and its repeated check |
| 21, closing comparison | N76 · 16 | YOLO11n COCO reference and recheck of the trained checkpoint |

The two `01a` rows marked `zero_shot` come from those later reference checks. Zero training frames means no fine-tuning on our sample. Both references and both trained models used the same 100 validation frames. The YOLO11n row preserves the precision stored in the saved table metadata.

The [pilot checks](pilot_checks.csv) include two derived timings. At 25 fps, the missing duration counts the 12 withheld images. Endpoint separation counts the 13 steps from frame 23 to 36. For YOLO, a value of 1 for `mosaic_closed_before_first_batch` records the trainer’s message before the first batch. The horizontal flip probability records the configured setting. The log does not count transformed images.

### 01b source map

[01b](../../notebooks/01_pilot/01b_label_policy.ipynb) keeps the ten code cells of the source notebook listed in the [notebook index](../../docs/notebook_sources.csv). The executed [record N78](sources.csv) begins with an extra Drive access check. The left column counts all published cells. The middle column counts only code cells in N78, starting at one.

| Published cell | N78 code cell | Evidence |
|---|---|---|
| 3, 5, 7 and 9 | 2–5 | Package requests, GPU, chosen sequences and frame counts |
| 11 | 6 | Per-split totals printed from `label_manifest.csv`, plus the annotation rules |
| 13 and 15 | 7–8 | Filter, evaluation limits, training settings and seed |
| 17 | 9 | Full-precision pretrained scores and number of predictions set aside |
| 19 | 10 | Runtime versions, training logs, times and both trained rows |
| 21 | 11 | Final comparison and decision |
| 22 | 6 and 9–11 | Summary of the saved results, added for readers |

The [policy table](label_policy.csv) transcribes the grouped manifest and the rows printed when the notebook wrote `comparison.csv`. The original execution notebook supplies these outputs. We did not recover the separate per-frame manifest or the standalone comparison file. The validation target column uses the shared marked-pedestrian count for all three rows. Zero-shot had no training images, boxes or training time. The first two values are zero and its time is blank.

`AP50` and `AP50_95` use the distractor filter. The `raw_` columns use the same detector predictions before that filter. `removed_predictions` counts boxes excluded before metric matching across all 750 images. `train_wall_seconds` covers the trainer call, including any final diagnostics. `eval_seconds` covers the validation loop and scoring after the model was loaded. Neither time measures live video performance. The [runtime table](label_runtime.csv) gives package names from cell 2 and versions where the log printed them. We did not infer missing versions from other sessions.

The scores in [pilot_detection.csv](pilot_detection.csv) round the 01b values to six decimals. The similar YOLO11n row in 01d came from a separate five-epoch run. [N60](sources.csv), code cell 12, records a fresh start from COCO weights and a new checkpoint for that model. Its rounded scores match A.

### 01c source map

[01c](../../notebooks/01_pilot/01c_pretrained_screen.ipynb) preserves the seven code cells of [N80](sources.csv). The first column counts every published cell, starting at one. The second counts only the original code cells.

| Published cell | N80 code cell | Evidence |
|---|---|---|
| 2 and 4 | 1 and 2 | Time budget, package requests, GPU, model order, input size, evaluation settings and thresholds |
| 6 | 3 | Validation camera, frame count and marked pedestrian boxes |
| 8 and 10 | 4 and 5 | AP filter, height groups, greedy matching, inference modes, memory and timing definitions |
| 12 | 6 | Original [benchmark export](benchmark_results.csv), printed model rows, baseline check and [mode probes](screen_probes.csv) |
| 14 | 7 | [Gate table](screen_gates.csv), elapsed time, failure list and [decision](screen_decision.csv) |
| 15 | 6 and 7, then 01d | Interpretation and comparison with the paired pretrained and epoch 5 rows in [pilot_detection.csv](pilot_detection.csv) |

The benchmark is the original CSV. Its SHA-256 is in [sources.csv](sources.csv). It retains lowercase model IDs and full checkpoint hashes. The other three tables transcribe the recorded outputs, using uppercase YOLO names. Join them by model name ignoring case. The gate table keeps the precision printed by N80. The 01c rows in the pilot summary round AP to four decimals.

**Accuracy and timing.** AP and recall are fractions. The `raw_` scores use all predictions before distractor filtering. Small, medium and large refer to original box heights below 50, from 50 to below 100, and at least 100 pixels. Batched time is wall time per frame for prediction from image paths, including reading and decoding. It covers all 750 images. The single-image time uses 20 fixed frames. Peak allocated and reserved GPU memory are in MiB. The elapsed time in the decision covers the screen from setup to the selection step. No training epoch was timed.

**Probes and checks.** The columns `cap300_frame1` through `cap10_frame750` give box counts on frames 1, 251, 501 and 750 under two limits. `iou_invariant` records whether changing the NMS threshold left predictions unchanged. For YOLO26, the active backend flag took precedence over the original model flag. Blank predictor flags mean no value was returned. Both YOLO26 variants passed the NMS-free check. The log identifies Ultralytics 8.4.241. The PyTorch and pycocotools versions are blank because the available outputs do not show them.

**Selection.** Gains in percentage points and the batch-time ratio use YOLO11n as the reference. YOLO11n is ineligible to replace itself. Challengers needed a gain of at least 3 pp in overall or small AP50, a time ratio below 2, valid mode and box limit, and a pass on either low-score check. `incremental_low_matches` counts additional greedy matches at 0.10 compared with 0.25. All challengers cleared the 787-match minimum. None reached the alternative recall threshold of 43.32%. The rule preferred an eligible YOLO26s. The provisional status records that the separate training-time requirement was still open. YOLO26s took 18.9% longer per frame than YOLO11n in batches of up to eight. On the 20 single-image calls, it took 30.29 versus 27.66 ms, about 9.5% longer. The scatter plot zooms in on 20–25 ms and 48–63% AP50.

### 01d source map

[01d](../../notebooks/01_pilot/01d_architecture_screen.ipynb) keeps the 17 code cells of the [N60 execution](sources.csv). The original `review.zip` holds 29 files. Its SHA-256 is recorded as `01d/review.zip` in the source index. Published cell numbers include Markdown and start at one. The middle column counts code only.

| Published cell | N60 code cell | Evidence |
|---|---|---|
| 3, 4, 6 | 1–3 | [Protocol](01d/protocol.json) and [run summary](01d/run.csv). Seed, versions, GPU, data split and decision settings. |
| 8–9 | 4–5 | [Camera totals](01d/sample.csv) grouped from `label_manifest.csv`. The [run summary](01d/run.csv) gives its SHA-256. |
| 11–12 | 6–7 | Evaluation functions and synthetic checks for duplicate boxes, distractors and height boundaries. |
| 14–15 | 8–9 | Prediction checks and scoring. [Mode checks](01d/mode_checks.csv) summarises the 12 original mode records. |
| 17, 18, 20 | 10–12 | Checkpoint handling and six fresh fits. [Training history](01d/training_history.csv) records loss, learning rate, time and memory for all 30 epochs. |
| 22 | 13 | [Six 960 px checks](01d/fit_960.csv), one row per model from its `fit_960.json`. |
| 24–25 | 14–15 | [Ranking](01d/full_ranking.csv), [recommendation](01d/recommendation.json), [12 checkpoint rows](01d/comparison.csv) and [paired differences](01d/paired_summary.csv). |
| 27 | 16 | Original [accuracy and cost](../../docs/01d/accuracy_and_cost.png) and [loss plots](../../docs/01d/loss_curves.png) from the ZIP. |
| 29 | 17 | The final message confirms that the seed-448 repeat was off. |
| 30 | 15 and 17 | Reader summary and [AP50 chart](../../docs/01d/ap50_change.png), using the saved scores and seed status. |

**Reading the comparison.** `zero_shot` means the COCO checkpoint. `trained` means the final checkpoint at epoch 5. AP and recall are fractions. The size columns use original-image heights below 50 px, 50 to below 100 px and at least 100 px. `raw_` scores precede distractor filtering. Counts and precision, recall and F1 at 0.25 use filtered boxes. The low-score diagnostics use raw detections.

**Two references.** In [paired_summary.csv](01d/paired_summary.csv), each change is the trained score minus that model’s own pretrained score. In [full_ranking.csv](01d/full_ranking.csv), gains compare trained models with trained YOLO26s. Its gate fields are blank because it is the reference. We used full precision before rounding. The AP50 gain for YOLO26m is 6.732564 pp. Spearman’s ρ compares the six pretrained ranks with the six trained ranks for each AP measure. There are no ties.

**Run conditions.** All six models completed in one T4 session with no recorded resource failures. Mean epoch time uses epochs 2–5 at 640 px. It includes data loading and optimisation and excludes separate validation and checkpoint writes. The 960 px check used four batches of eight training images. The peak shown in the ranking is allocated memory in MiB. Divide by 1,024 for GiB. The `coco` field in the protocol gives pycocotools 2.0.11. The log did not identify the lap version.

**Provenance.** We preserved the original protocol, ranking, recommendation, paired table and both exported figures byte for byte. `selection_checks.csv` was identical to `full_ranking.csv`, so we publish one copy. The comparison drops only `checkpoint`, `run_dir` and `session`. The training history drops only `session`. These fields contain Drive paths or private identifiers. The run table retains the number of distinct sessions. The original manifest was checked against the expected Policy A digest and grouped by camera. It identifies frames and positive counts, without box coordinates.

## Formal development

### 02A source map

[02A](../../notebooks/02_detection/02A_yolo_grid.ipynb) uses three YOLO26m configurations, two pretrained references and 750 validation frames from MOT17-13. The first column below counts all cells from the notebook title. The second counts only the code cells in the published notebook.

| Cells | Code | What to check |
|---|---|---|
| 1–5 | 1–3 | [Protocol](02A/protocol.json). Tesla T4, seed 447, Ultralytics 8.4.241 and the training, scoring and selection settings. |
| 6–8 | 4 | [Architecture decision](02A/architecture_decision.json). The subset comparison is a record of [01d](#01d-source-map), separate from these full-data runs. |
| 9–11 | 5–6 | [Dataset fingerprint](02A/dataset.json). The original 01d sample was also checked within the full split. |
| 12–17 | 7–10 | [Validation rows](02A/validation.csv) and [20 mode checks](02A/modes). Each row has one original `{run}_e{epoch:02d}_mode.json`. The end-to-end, IoU-invariance, detection-cap and restoration checks passed. |
| 18–25 | 11–15 | [Training history](02A/training.csv) and [Y3 rate choice](02A/Y3_choice.json). Y2 epoch 1 won the twelve-row 640 px comparison. Y3 began from COCO weights at 960 px. |
| 26–30 | 16–18 | [Compute](02A/compute.csv), [selected checkpoint](02A/best_trained.json), [tracking manifest](02A/tracking_manifest.json), original [validation](../../docs/02A/validation_curves.png) and [training](../../docs/02A/training_curves.png) plots. |
| 31–34 | Saved records | [Resolution comparison](../../docs/02A/resolution_and_training.png) and the 20-row table use [validation.csv](02A/validation.csv). Z960 minus Z640 changes the input resolution. Y3 minus Z960 compares training at 960 px. |

### 02B source map

[02B](../../notebooks/02_detection/02B_faster_rcnn_grid.ipynb) starts each training run from the same transferred two-class predictor. COCO and Init are references. Both are outside the competition among the 18 trained checkpoints.

| Cells | Code | What to check |
|---|---|---|
| 1–5 | 1–3 | [Protocol](02B/protocol.json) and [compute](02B/compute.csv). Tesla T4, seed 447, Torchvision 0.29.1+cu130, three constant learning rates and native NMS. The setup table also uses [02A compute](02A/compute.csv). |
| 6–8 | 4–5 | [Dataset fingerprint](02B/dataset.json). Both grids used marked class-1 pedestrians in MOT17. |
| 9–17 | 6–10 | [Validation rows](02B/validation.csv). Column `run` distinguishes COCO, Init and F1–F3. The final detector filter keeps Torchvision label 1 after the detector’s 300-box cap. |
| 18–22 | 11–13 | [Training history](02B/training.csv) and [session boundaries](grid_sessions.csv). F3 resumed at epoch 6. The executed copy has one additional progress check after code cell 12. It checked saved files. The public code cell 13 corresponds to executed code cell 14. |
| 23–27 | 14–16 | [Selected checkpoint](02B/best_trained.json), [tracking manifest](02B/tracking_manifest.json), original [validation](../../docs/02B/validation_curves.png) and [training](../../docs/02B/training_curves.png) plots. |
| 28–31 | Saved records | [Changes from the original references](../../docs/02B/reference_changes.png) use [02A](02A/validation.csv) and [02B](02B/validation.csv), each at its own input setting. The table and curves use scene 13 only. |

### How the two grids connect

**Data and scores.** The two `dataset.json` files match byte for byte, as do the two private frame manifests (SHA-256 `e7d84316726033a314e970a393a889e25cd6aa9d8cd2323f7893d5efcb92e515`). The split contains 47,771 marked boxes in 2,991 training frames and 11,642 in 750 validation frames. Both runs used Torch 2.14.1+cu130 and pycocotools 2.0.11. The protocol field `coco` records the latter. All 40 AP50 and AP50–95 pairs match the [combined detector table](../validation_detection.csv). The [learning curves](../learning_curves.csv) contain the same 60 training epochs.

**Training effort.** The [session table](grid_sessions.csv) numbers sessions within each run. Session 2 for F3 continues the same seed. Ten epochs gave each YOLO run 501 optimizer calls and each Faster R-CNN run 14,953. The YOLO trainer accumulates gradients. Faster R-CNN attempted 14,960 updates and skipped seven per run. The measured ratio of updates is 29.85. These counts do not measure how much the weights changed.

**From detection to tracking.** The [six handoff rows](grid_handoff.csv) match the two tracking manifests to the `sources` field of 03’s `protocol.json` by model, epoch, checkpoint digest, detection-cache digest and AP50. The caches precede annotation-dependent filtering. The [source index](sources.csv) gives the SHA-256 values of `grid_review.zip`, `faster_rcnn_review.zip` and `tracking_review.zip`. The two original tracking ZIPs were unavailable for whole-file hashing. Each cache digest identifies one prediction file inside a ZIP.

**Public extracts.** The original review archives had 59 entries for 02A and 38 for 02B. Both passed ZIP integrity checks. Neither included a per-file checksums manifest. The protocol, dataset, compute, YOLO decision and mode records and four exported plots are unchanged. The validation tables and selected-checkpoint records omit `cache`, `checkpoint` and `session`. Training tables omit `session`, plus `checkpoint` and `key` in 02B. The tracking manifests omit `cache` and `checkpoint` paths. We kept all exported score digits and file digests. The two additional comparison charts use those saved scores.

### 02A.2 source map

[Notebook](../../notebooks/02_detection/02A_2_learning_rates.ipynb) · [Grid](02A_2/grid.csv) · [Archive digests](sources.csv)

The `with_Y6` run added Y5, Y4 and Y6, in that order. The earlier runs and pretrained references remain in [02A](02A/validation.csv). Cell numbers below count markdown and code from 1. The second column counts only code cells.

| Cells | Code | Evidence and use |
|---|---|---|
| 3–8 | 1–5 | The [protocol](02A_2/protocol.json) records the completed design, original grid digest and run order. [complete.json](02A_2/complete.json) identifies the original files passed to 02A.3. |
| 10–13 | 6–9 | [Dataset fingerprint](02A_2/dataset.json) and [pretrained weights digest](02A_2/source.json) agree with 02A. The validation split is all 750 frames from MOT17-13. |
| 15–23, 25–26 | 10–20 | [Training](02A_2/training.csv) contains the 30 new epochs. [Validation](02A_2/validation.csv) contains their 18 scored checkpoints. [Sessions](02A_2/sessions.csv) groups the jobs by run and session. The [selected checkpoint](02A_2/best_trained.json) was Y5 at epoch 2. |
| 28–29, 31–33 | 21–25 | [Compute](02A_2/compute.csv) is the original `figures/06_cost_accuracy.csv`. Training minutes and peak allocated GiB agree with the epoch logs. Inference time is per frame with batch size eight. |
| 34–37 | Saved results | [Rate grid](../../docs/02A_2/rate_grid.png) and [epoch curves](../../docs/02A_2/learning_rate_curves.png) use the recorded scores. The derived [grid](02A_2/grid.csv) compares each peak with the pretrained model at its resolution and compares epochs 2 and 10 within each run. |

All 36 entries in `02A2_review.zip` passed the ZIP integrity check. Ten of the eleven files named in the completion record were present and matched their digests. The eleventh, the separate `tracking_validation.zip`, was unavailable for a fresh hash check. The completion record refers to the original files before public extraction. The 02A.3 protocol records its digest as `extension_sha`.

### 02A.3 source map

[Notebook](../../notebooks/02_detection/02A_3_yolo_screen.ipynb) · [Eligible peaks](02A_3/eligible_peaks.csv) · [Archive digests](sources.csv)

**Why the workflow changed.** The first notebook (`02A.3-1`) allowed an independent Y6 fit and a 150-minute wait for 02A.2. The parallel revision (`02A.3-2`) read the completed extension, removed the timed wait and split screening and repeats into separate passes. The recorded `After_02A2` copy required the six-run grid because 02A.2 already supplied Y6. Its digest matches [the recorded notebook source](../../docs/notebook_sources.csv). The [source index](sources.csv) lists all three designs. The earlier notebooks describe alternative workflows and add no scored runs to the table.

The [protocol](02A_3/protocol.json) identifies the full merge, both controls and the software for each new job. The [dataset fingerprint](02A_3/dataset.json) and [weight digest](02A_3/source.json) match the completed grid. All three YOLO stages also share the same private frame manifest. All 66 listed files in `02A3_v2_review.zip` matched their checksums.

| Cells | Code | Evidence and use |
|---|---|---|
| 3–8, 10–13 | 1–10 | Preparation reads the completed extension. [Plan](02A_3/plan.csv) lists 26 configurations. [Shards](02A_3/shards.csv) lists 20 new jobs and four repeat jobs. Position gives the planned order across the shards. |
| 15–18, 20–23 | 11–18 | The original evaluator scored six scheduled epochs per new job. [Validation](02A_3/validation.csv) contains 120 new records at seed 447. [02A](02A/validation.csv) and [02A.2](02A_2/validation.csv) supply 38 more, including the two pretrained references. |
| 25–29, 31 | 19–24 | [Training](02A_3/training.csv) covers 200 epochs. [Session totals](02A_3/sessions.csv) cover both the screen and the repeats. Y19, Y23 and Y25 each span two recorded sessions. |
| 32–33 | 25–26 | [Effects](02A_3/effects.csv) compares peaks, epoch 1 and epoch 10 with each control. [Interaction](02A_3/interaction.csv) uses combined − freeze − Mosaic + control at each epoch. [Stopping](02A_3/stopping.csv) replays two consecutive checks without a strict AP50–95 improvement. |
| 35 | 27 | The first merge chose two distinct configurations and fixed their epochs in the [repeat plan](02A_3/repeat_plan.json). The final merge kept [Y11 at epoch 2](02A_3/best_trained.json) and included 40 [repeat training epochs](02A_3/repeat_training.csv), 24 [repeat scores](02A_3/repeat_validation.csv) and six [fixed-epoch comparisons](02A_3/fixed_epoch_repeats.csv) including seed 447. |
| 36–43 | 28–35 | Report cells render plots and overlays from the private caches. The public [control comparisons](../../docs/02A_3/control_gaps.png) and [seed comparison](../../docs/02A_3/seed_repeats.png) use the aggregate tables. |
| 44–48 | Saved results | [03.3](../../notebooks/03_tracking/03_3_secondary_detector.ipynb) restricted the pool to [138 rows](../secondary_screen.csv) from Y4–Y26. [Eligible peaks](02A_3/eligible_peaks.csv) takes one maximum per run. It leaves the control blank for Y4–Y6, which the source effects table pairs with themselves. |

**Selection.** The 02A.3 training screen compared 26 runs × six epochs. The later secondary screen excluded Y1–Y3 and all repeats. Both chose Y11. The public table orders peaks by AP50–95, then AP50, earlier epoch, smaller input and ID. Y13 and Y15 share the same AP and prediction digest at every measured epoch. Their checkpoint digests differ. The records do not establish why. All 138 eligible AP pairs and all 182 YOLO AP pairs in the [combined table](../validation_detection.csv) agree with the original exports.

**Session records.** Each row groups consecutive completed epochs by run and anonymised session. The 20 new jobs used six recorded sessions and the repeats used two more. They count session identifiers. Physical GPU counts and failed attempts cannot be inferred from them. Times sum training seconds only. Peak memory is the maximum allocated MiB. The 29 groups for Y1–Y26 agree with the merged `runtime.csv`. The four repeat groups come from the repeat epoch log.

**Public extracts for both extensions.** We kept the original design, data and source records, the completion marker, cost table, plan, shard assignments, effects, interaction, stopping and fixed-epoch records. Validation, training and selected-checkpoint extracts omit private path fields (`cache`, `checkpoint` and `loss_source` where present) and replace session identifiers with local labels. The public tables keep the exported precision. The selected flags refer to the stage that produced each table. No weights, raw prediction files, frame lists or overlays are included.

### 02A.4 source map

[Notebook](../../notebooks/02_data/02A_4_mot20_scaling.ipynb) · [Protocol](02A_4/protocol.json) · [MOT20 record](02A_4/mot20_source.json) · [Terms](../../docs/methods.md#data)

| Cells | What the files establish |
|---|---|
| 3–16 | [Dataset](02A_4/dataset.json) and [membership](nested_membership.json) identify the input split. The MOT17 membership files from 02A.4, 02C and 02C.2 match byte for byte. The frame-selection functions have the same structure. |
| 18–33 | The [training log](02A_4/training.csv) records three epochs for each run. [Sessions](02A_4/sessions.csv) totals optimizer calls, time and peak allocated memory. The four jobs used a Tesla T4. The original completion records and version lists are under [job records](02A_4/job_records/). |
| 35–39 | [Validation](02A_4/validation.csv) contains 12 scores. [Z960](02A_4/Z960.csv) is the pretrained reference. [MOT20 counts](02A_4/mot20_counts.csv) aggregate 8,931 additional frames by sequence. D20 combines these with D100. |
| 40–43 | [Epoch 3](02A_4/epoch3.csv) supplies the [original curve](../../docs/02A_4/size_curve.png) and [D20 minus D100](../../docs/02A_4/mixed_changes.png). The latter uses unrounded AP. [Scaling](scaling.csv) is the shorter table. |

The archived membership lists contain frame-level data. We publish [per-camera counts](nested_counts.csv) and digests instead. The original job markers refer to private files. The checksum count in [the archive index](../sources.csv) covers the review archive only.

### 02A.5 source map

[Notebook](../../notebooks/02_data/02A_5_camera_folds.ipynb) · [Protocol](02A_5/protocol.json) · [Fold plan](02A_5/fold_plan.csv)

| Cells | What the files establish |
|---|---|
| 3–16 | Four cameras × two settings yielded eight fits. Each job excluded one training camera from fitting and scored all its frames. The original Y3 and Y11 settings came from 02A and 02A.3. |
| 18–30 | The [training log](02A_5/training.csv) covers 80 epochs. [Sessions](02A_5/sessions.csv) identifies the split after epoch 2 for CV10_Y11. [Validation](02A_5/validation.csv) has 32 trained rows and eight paired references. A pretrained row appears for each fit, so the eight rows cover only four cameras. |
| 32–34 | [Epoch scores](02A_5/epoch_scores.csv) contains all 32 trained evaluations. [Fold scores](02A_5/fold_scores.csv) selects Y3 epoch 1 and Y11 epoch 2. [Fixed pairs](02A_5/fixed_pair_differences.csv) matches [camera_folds.csv](../camera_folds.csv) byte for byte. [Macro averages](02A_5/macro_average.csv) give equal weight to each camera. |
| 35–37 | [Matched epochs](02A_5/matched_epochs.csv) and [means](02A_5/macro_by_epoch.csv) supply the [epoch comparison](../../docs/02A_5/fold_epochs.png). The [paired chart](../../docs/02A_5/camera_pairs.png) uses the fixed pairs. [Stability](02A_5/stability.csv) measures each camera’s range and epoch 1 to 10 change before averaging. |

The four cameras share training footage across folds. The mean of their individual ranges differs from the range of the four-camera means. The 42 files listed in the review archive passed checksum verification. The worker writes a separate `complete.json` for each fit. Those eight markers were outside the archive, so their private checkpoint digests could not be independently checked.

### 02C source map

[Notebook](../../notebooks/02_data/02C_y3_size_curve.ipynb) · [Protocol](02C/protocol.json) · [Selection record](02C/summary.json)

- Cells 2–14 check the [grid ranking](02C/grid_ranking.csv) and [dataset](02C/dataset.json). The recorded `auto` run selected Y3 at epoch 1. The public setting is `plan`. The Faster R-CNN training branch was unused.
- Cells 16–29 fit the quarter and half sets, then reuse the original 02A full-data run. [Epoch logs](02C/training_history.csv) and [sessions](02C/sessions.csv) separate the new and imported fits. [Score records](02C/scoring.csv) cover four new validation scores and three training probes.
- Cells 31–36 use [size_curve.csv](02C/size_curve.csv) for [loss and AP](../../docs/02C/size_curve.png) and [the training sample](../../docs/02C/matched_AP.png). The [full-data epoch-2 reference](02A/validation.csv) for the budget comparison comes from 02A.

### 02C.2 source map

[Notebook](../../notebooks/02_data/02C_2_y11_size_curve.ipynb) · [Protocol](02C_2/protocol.json) · [Dataset](02C_2/dataset.json)

- Cells 2–10 verify the nested samples and original Y11 records. The four input hashes in the protocol match the original 02A.3 export. Public mode is `check`. The recorded run used `train`.
- Cells 12–18 use [the subset environment](02C_2/environment.json), [training logs](02C_2/training_history.csv) and [sessions](02C_2/sessions.csv). The original [Y11 environment](02A_3/protocol.json) matches on Torch, Ultralytics and pycocotools. Both sessions recorded Tesla T4 GPUs. Missing memory fields on reused rows are unreported here.
- Cells 19–22 use [size_curve.csv](02C_2/size_curve.csv) for [loss and AP](../../docs/02C_2/size_curve.png) and [training-sample scores](../../docs/02C_2/matched_AP.png). The [scoring records](02C_2/scoring.csv) include the three probes. The original [Y11 evaluation](02A_3/validation.csv) supplies the full-data comparison.

**Reading both curves.** The 25%, 50% and 100% samples contain 748, 1,496 and 2,991 frames from the same four videos. Each probe uses the same 748 training frames. Validation uses all 750 frames of MOT17-13. The original `matched_AP.png` files match the scoring images across sizes. The [update plot](../../docs/02A_4/updates.png) instead uses [24 measurements](update_comparison.csv), including six checkpoints from each original full-data fit. The 02A.4 schedule lasts three epochs, which changes the learning-rate trajectory.

**Public records.** We kept the archived settings, aggregate scores and original size plots. We removed file paths, replaced session identifiers with local labels and omitted the local loss source, nested mode diagnostics and private checkpoint paths. Session labels are local to this four-study comparison. Timings sum completed training epochs. The Y3 archive passed ZIP integrity checks and had no per-file checksum manifest. Archive hashes and verification coverage are in [sources.csv](sources.csv).

### Tracking and recovery on MOT17-13

Each comparison below uses validation data. The three masks move interruptions within a single sequence. They give three paired observations per gap duration, all on the same scene.

| Notebook | Where to check the figures and decisions |
|---|---|
| 03 | [Intact ranking](03/clean_ranking.csv) and [burst scores](03/burst_by_seed.csv) come from `tracking_review.zip`. The [gap starts](03/gaps.csv) repeat across durations. The separate [speed check](03/kalman_minus_v2.csv) comes from `formal_b2_speed_check.zip`. |
| 03.1 | From `count_reliability_review.zip`, [raw counts](03_1/raw_counts.csv) give signed and absolute errors, [time matching](03_1/offset_standardization.csv) holds matches fixed and [display rules](03_1/display_rules.csv) rematch after filtering. Use `Y_selected_trained` for Y3. |
| 03.2 | [Summary](03_2/summary.csv), [paired changes](03_2/paired_masks.csv) and [counts](03_2/count_summary.csv) come from `rife_review.zip`. [Repeat totals](03_2/repeat_totals.csv) sum the 450 hidden rows for Repeat and 25-frame gaps in its `frames.csv`. Precision in the notebook averages the three mask scores. A ratio of pooled counts has different weights. |
| 03.2B | [Array differences](03_2B/by_method.csv), [trajectory comparisons](03_2B/trajectories.csv) and [score pairs](03_2B/score_comparison.csv) come from `03_2B_mismatch.zip`. The drift chart plots 100 × (replay F1 − original F1) per mask and duration. |
| 03.3 | The [receipt](03_3/pretest_fields.json) from `secondary_review.zip` identifies the cutoff, Y11 checkpoint and [tracking evidence](03_3/clean_tracking.json). The [inventory](03_3/inventory.json) records the source timestamps and hash of the [screen](03_3/eligible_screen.csv). Only the private source directory names were removed from the inventory. |

The [archive list](sources.csv) records the original hashes. Figures use aggregate scores. All differences use the underlying values before display rounding.

### 04 source map

[04 · One-second display rule](../../notebooks/04_evaluation/04_tracking_v4.ipynb) used two static internal holdouts from the MOT17 training split. For the primary Y3 comparison, both scene-specific gains had to be defined and strictly positive. The intervals describe sensitivity to time blocks. Their signs do not decide the result.

| Record | What it establishes |
|---|---|
| [Protocol](04/protocol.json) and [Addendum A](04/addendum_A.json) | Original machine-readable text of the comparison, planned estimand, tracker settings, six-block resampling, secondary admission and offline conditions. |
| [Gap schedule](04/gaps.csv) and [expanded timestamps](04/hidden_frames.csv) | The held-out gap file starts with SHA-256 `d6636b28`. Its expansion starts with `38c0c1bb`. The three masks use six starts per scene at four durations. The distinct [scene 13 mask file](03/gaps.csv) starts with `1831d9c5` and serves as a generator check. |
| [Final pretest record](04/pretest_record.json) | The status and inclusion flags keep Y3 primary, Z960 as reference, Y11 secondary and RIFE excluded. The original RIFE reason field retains provisional wording. The [replay results](03_2B/by_method.csv) document the observed mismatch. The archived record is unchanged. |
| [Completion record](04/completion.json), [runtime](04/runtime_summary.csv) and [joint manifest](04/primary_manifest.json) | The receipt omits the private directory. The log records the start of the single T4 run. The manifest ties both sets of detector outputs to the same pretest record. |
| [Run fingerprints](../test_provenance.json) | The 19-function v4 engine starts with `0136010e`. The sealed FINAL record starts with `16110648`. The file lists full SHA-256 values for the plans, input fingerprints, caches and model weights. |
| [Original member manifest](04/checksums.json) | All 401 entries from `primary_locked_review.zip`. The list identifies private outputs without publishing boxes, track files or images. |
| [Intervals on development scene 13](04/validation_intervals_13.csv) and [held-out intervals](../test_precision.csv) | The first file is the Addendum A validation reference. The second comes from `primary.csv`. [Block counts](../test_block_counts.csv) contain the Y3 rows of the two `block_counts.csv` files. [Reconstruction instructions](../README.md#final-evaluation) describe all 46,656 ordered resamples per estimate. |
| [Policy scores](../test_display.csv), [intact tracking](../test_tracking.csv) and [recovery](../test_recovery.csv) | Per-scene `display.csv`, `clean.csv` and `summary.csv`. Coverage counts retained proposals. Recall counts matched labelled positions. HOTA and ID switches use the entire sequence. |
| [Headline counts](../test_counts.csv) and [signed errors](04/counts_one_second.csv) | `count_headline.csv` and `counts_one_second.csv` use the same hidden timestamps, before display filtering. The intact full-sequence bias in `clean.csv` uses scored boxes after exclusions. |

### 04B source map

[04B · Table 4](../../notebooks/04_evaluation/04B_detector_table.ipynb) compares Y11 and F3, selected on validation AP50–95, with Y3 and Z960 as references. The team recorded adoption before 04 began. The separate F3 inference pass took place after both tracking scenes were complete. No detector selection or recovery decision changed.

| Record | What it establishes |
|---|---|
| [Approval timeline](04B/approval_timeline.json) and [04 runtime](04/runtime_summary.csv) | The confirmed note shown in the team screenshot records 00:26 and 00:39 on 27 December 2026 in Amman. The first 04 runtime entry is at 01:01:16 local. The private note is not reproduced. These records support the sequence of events without independently proving the first read time. |
| [Addendum B](04B/plan.md) and [run identifiers](../test_provenance.json) | Public summary of the detection supplement, with the original plan hash and the reviewed 04B notebook hash. |
| [Public provenance](04B/provenance_public.json) | The original `provenance.json` fields with the private directory removed from the 04 receipt. The six `raw_sha256` entries match the [04 manifest](04/primary_manifest.json). The `weights` field includes the F3 state. |
| [Completion evidence](04B/completion_evidence.json), [runtime](04B/completion_runtime.json) and [block ledger](04B/F3_blocks.json) | The execution output confirms both scenes and the archive digest. The summary identifies its sources. The separate 04B Drive receipt is not bundled. The ledger lists 17 blocks on 04 and nine on 09. |
| [All nine original checksums](04B/checksums.json) and [Table 4](../test_detection.csv) | The member list is unchanged. The published detection CSV is byte-identical to `table4.csv`. The original full predictions remain private. |

The [archive list](sources.csv) identifies each review ZIP by SHA-256. Derived public summaries have their own bytes. Original archive checksums apply to the named original members only.

### Other development tables

| Table | How to read it |
|---|---|
| [scaling.csv](scaling.csv) | 02A.4. D25, D50 and D100 use MOT17. D20 adds MOT20. The three-epoch schedule differs from that of the main grid. |
| [fold_epochs.csv](fold_epochs.csv) | 02A.5. Each mean weights the four training cameras equally. Each camera is excluded from its own training fold. |
| [y3_frames.csv](y3_frames.csv) | 02C. Epochs 1 and 10 for Y3. See the [Y11 results](../frame_curve.csv) for epochs 2 and 10. The probe covers a common sample of 748 training frames. |
| [tracking_selection.csv](tracking_selection.csv) | 03 clean ranking followed by 03.3 Y11. Init is diagnostic. Y11 was assessed separately, after Y3 was fixed. |
| [recovery_13.csv](recovery_13.csv) | 03. Means over three gap patterns. HOTA and IDF1 use the sequence. Gap columns cover only missing timestamps. |
| [speed_check.csv](speed_check.csv) | 03. Alternative Kalman speed minus the original two-observation estimate. Positive MAE_saved means lower count error under the alternative. This separate comparison uses its own matching procedure. |
| [time_matching_13.csv](time_matching_13.csv) | 03.1. Precision of retained boxes minus the time-matched reference. For 1 s use 25 missing frames. The pooled row combines patterns within camera 13. |
| [counting_13.csv](counting_13.csv) | 03.1. Raw count error on the hidden timestamps, in people. Hold keeps the last observed count. Constant16 always reports 16. Clean uses intact video. |
| [rife_replay.csv](rife_replay.csv) | 03.2B. Each mask seed and duration has four methods. Compare RIFE with each of the other three in each run. [Raw array checks](../replay_check.csv) apply before tracking. |

The [source list](sources.csv) identifies the original notebooks by their archive inventory IDs and the review ZIPs by filename. Code cells are numbered from 1, skipping Markdown cells. The digests identify the original records. They do not certify a new execution. Original outputs, review archives and run-specific paths stay in the private archive.
