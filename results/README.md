# Reading the aggregate tables

[Project overview](../README.md) · [Walkthrough](../00_Start_here.ipynb)

The tables are derived from saved exports. Paths, full detector outputs, frames, private run identifiers and per-person records are excluded. In these tables **AP, HOTA, IDF1, precision and recall are fractions** unless a column is marked `_pct` or `_pp`. Multiply fractions by 100 to obtain percents. A percentage point is a difference between percentages. Blank values indicate a missing measurement or an undefined metric.

[Pilot and validation evidence](history/README.md) covers the earlier experiments, including the SSDLite controls, mixed MOT20 run, changes across cameras, speed check and paired RIFE replay scores. The [experiment history](../docs/experiment_history.md) explains how each result affected the next decision.

## Final evaluation

[04 source map](history/README.md#04-source-map) · [04B source map](history/README.md#04b-source-map) · [Plan and engine fingerprints](test_provenance.json)

Read the saved tables without running the research notebooks. In the policy table, **coverage** equals retained boxes divided by all emitted B2 boxes, before exclusions. **Recall** equals true matches divided by labelled pedestrian positions. A one-second interruption lasts 30 frames on both test cameras.

| File | Source | How to read it |
|---|---|---|
| [test_precision.csv](test_precision.csv) | 04 · primary.csv | For each camera, the pooled row combines the three masks within that camera. Divide retained_tp by retained_scored, convert to percent and subtract time_reference_pct. The lower and upper bounds come from the saved block bootstrap. |
| [test_display.csv](test_display.csv) | 04 · per-camera display.csv | Filter to Y_selected_trained, pooled, 30 missing frames. Compare All, First 6 frames and v2 rematched. The latter is the full display rule. |
| [test_counts.csv](test_counts.csv) | 04 · count_headline.csv | Headcount mean absolute error in people per frame. B2_minus_Hold is positive if B2 has higher error. |
| [test_tracking.csv](test_tracking.csv) | 04 · clean.csv | Intact video. Y_selected_trained means Y3, secondary_Y11 means Y11 and Y_pretrained_960 means Z960. |
| [test_recovery.csv](test_recovery.csv) | 04 · summary.csv | Recovery by method and gap length. HOTA concerns the sequence. Gap metrics concern missing intervals. |
| [test_detection.csv](test_detection.csv) | 04B · table4.csv | Intact detections. The 12 rows include each scene and the pooled set. The small and medium bins on 09 have no targets. |

**How to reproduce the intervals from the saved counts.** [Block counts](test_block_counts.csv) combines the Y3 rows of the two `block_counts.csv` files. Each scene has three masks, six blocks per mask and 30 steps per gap. For one scene, use a single mask or pool all three. Draw six block numbers with replacement, using the same numbers across the included masks. For each step, sum the counts across the selected blocks with their multiplicities. Divide `correct` by `scored` and weight this precision by `retained_scored`. Subtract that weighted average from total `retained_correct` divided by total `retained_scored`. Multiply by 100 for percentage points. Steps with zero weight contribute nothing.

Enumerate all 46,656 ordered draws. The bounds are the 2.5th and 97.5th percentiles with linear interpolation. Every draw in these eight comparisons had a defined result. The counts allow a separate reconstruction of the intervals without box coordinates, footage or model weights.

**Link between 04 and 04B.** [Selected run identifiers](test_provenance.json) come from the final plan, 04 scene identities and 04B provenance. The two records agree on the scene fingerprints, each raw YOLO cache and the locked manifest. The 26 F3 blocks belong to 04B alone. These digests establish file identity. The signed note, private paths and executed notebooks stay outside the repo.

**Two different comparisons.** The time-matched reference weights each offset according to how many scored boxes the rule retains. Against this reference the gains round to +0.47 and +0.52 pp. Against the simple six-frame cutoff they round to +0.47 and +0.54 pp. Use the former for the primary question and the latter to describe the extra display checks.

## Development

The initial grids have their own [02A](history/README.md#02a-source-map) and [02B](history/README.md#02b-source-map) records. Each has two reference rows, 18 scored training checkpoints and ten epochs of training history per configuration. The [handoff table](history/grid_handoff.csv) identifies the six sets of detections used in 03.

| File | Source | Contents |
|---|---|---|
| [validation_detection.csv](validation_detection.csv) | 02A, [02A.2](history/README.md#02a2-source-map) and [02A.3](history/README.md#02a3-source-map) via the final 02A.3 merge, plus 02B | YOLO baselines and Y1–Y3 come from 02A, Y4–Y6 from 02A.2 and Y7–Y26 plus four repeats from 02A.3. Repeat IDs carry seed suffixes. The table also covers both starting models and three Faster R-CNN fits. Sizes for Faster R-CNN use min_size and max_size. |
| [secondary_screen.csv](secondary_screen.csv) | 03.3 | Eligible Y4–Y26 only, 23 × 6 epochs. The first three configurations were in the original grid. |
| [learning_curves.csv](learning_curves.csv) | 02A.3 and 02B | Ten training epochs per main fit. Validation AP is recorded at 1, 2, 3, 5, 7 and 10. YOLO loss sums box, classification and L1 components. Faster R-CNN uses its own loss. Compare trends within a model. |
| [update_comparison.csv](history/update_comparison.csv) | 02A, 02A.3, 02A.4, 02C and 02C.2 | [Plot](../docs/02A_4/updates.png) of AP50–95 against measured updates. The three-epoch and ten-epoch schedules are separate. |
| [frame_curve.csv](frame_curve.csv) | 02C.2 | Y11 learning curves by frame count. The common 748-image training probe was measured at epoch 2. |
| [camera_folds.csv](camera_folds.csv) | 02A.5 | Exclude one training camera per fold. The macro row weights each camera equally. See the [equal-epoch comparisons](history/02A_5/matched_epochs.csv) for the same settings at four checkpoints. |
| [validation_rife.csv](validation_rife.csv) | 03.2 | Gap recovery on validation scene 13 only. The original four methods cover four durations each. |
| [replay_check.csv](replay_check.csv) | 03.2B | Count of disagreements in raw detection arrays and tracker inputs by image method. |
| [sources.csv](sources.csv) | Private source archives | SHA-256 of each input archive. The member count is present when a checksums.json manifest was checked. |

The supplied script checks table arithmetic. Recomputing AP or HOTA requires private inputs. The block counts above support the interval calculation separately. No protected test sequence needs to be opened to inspect this release.
