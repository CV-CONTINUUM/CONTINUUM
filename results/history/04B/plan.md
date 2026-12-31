# Addendum B · Detection on intact frames

This is a public summary of the plan. The [run identifiers](../../test_provenance.json) include the SHA-256 of the original Addendum B, which contains team details, and the source notebook reviewed before launch. The [timeline](approval_timeline.json) records the two confirmations.

## Selection and order

Select the highest validation AP50–95 among eligible trained configurations in each family on all 750 frames of MOT17-13. Y11 at epoch 2 and F3 at epoch 1 were the selected rows. Report both alongside Y3 at epoch 1 and pretrained Z960. Include both scenes separately and a pooled row for each configuration.

After 04 sealed its joint results, verify the same input and label fingerprints and reuse all six raw YOLO caches. Run only F3 on intact frames. Keep the two-stage model’s native resizing, score thresholds and suppression. The [inference record](provenance_public.json) lists the exact settings. No artificial gaps, tracking, interpolation or new selection enter Table 4.

## Scoring

Use marked class 1 boxes clipped to the image. Remove detections that overlap only a distractor from classes 2, 7, 8 or 12 at IoU ≥ 0.50. Keep a detection if a valid target also overlaps at that threshold. Report unfiltered AP separately.

- Average precision uses a detection floor of 0.001, a maximum of 100 detections per image for scoring and 101 recall levels. Report AP50 and the average over ten IoU thresholds from 0.50 to 0.95.
- Group boxes by original height. Small means below 50 pixels, medium means 50 to below 100 and large means at least 100. Leave AP blank for unsupported bins.
- At confidence ≥ 0.25, match greedily by descending score with one match per labelled pedestrian at IoU ≥ 0.50. Derive precision, recall and F1 from counts.
- Score pooled AP over the combined 1,575 images with distinct image IDs. Recompute pooled ratios from summed counts. The [published table](../../test_detection.csv) contains all twelve rows.

The pooled column is descriptive. Report the two scenes first and retain the original tracking decision.
