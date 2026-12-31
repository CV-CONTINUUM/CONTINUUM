# Why the early YOLO scores differ

[Experiment history](../experiment_history.md) · [Pilot scores](../../results/history/pilot_detection.csv) · [Six-model screen](../../notebooks/01_pilot/01d_architecture_screen.ipynb)

We compared YOLO11n and YOLO26n and added YOLO26m in the same pilot. Each model trained for five epochs at 640 pixels on 997 frames. The validation set contained 750 frames from camera 13.

| Detector | Early AP50 | Early AP50–95 | AP50–95 in the later six-model screen |
|---|---:|---:|---:|
| YOLO11n | 40.53% | 16.46% | 18.50% |
| YOLO26n | 42.53% | 17.71% | 18.05% |
| YOLO26m | 55.35% | 25.10% | 26.73% |

The medium model led the initial comparison. The early evaluator passed predictions directly to TorchMetrics. The later screen accounted for designated distractors, included separate pretrained baselines and tested whether each candidate fit the target GPU at 960 pixels. These are separate runs. We cannot attribute the change in score to any single detail.

The [label comparison](../../notebooks/01_pilot/01b_label_policy.ipynb) also showed why the targets matter. Adding classes 2 and 7 raised the number of positive training boxes from 15,920 to 18,786. Holding the validation targets fixed at 11,642, AP50 fell by 5.72 percentage points. We kept marked pedestrians as the target.

## Original training and scoring code

These excerpts from [record N82](../../results/history/sources.csv) preserve the earlier comparison. They use the dataset, settings and variables from that session. The embedded frame manifest, environment setup and plot export cells remain in the original notebook.

<details>
<summary>Cell 5 · Train the two smaller models</summary>

```python
TRAINING_RESULTS={}
assert ready and input("Type TRAIN to run both models: ").strip()=="TRAIN", "Training skipped"
RUNS_DIR=ROOT/'yolo11n_vs_yolo26n'/uuid.uuid4().hex[:10]
RUNS_DIR.mkdir(parents=True)
print(RUNS_DIR)
for name,weights in MODEL_CONFIGS.items():
    seed_everything()
    gc.collect()
    torch.cuda.empty_cache()
    model=YOLO(weights)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    model.train(data=str(DATA_YAML),project=str(RUNS_DIR),name=name,device=DEVICE,**TRAIN_KWARGS)
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    ckpt=Path(model.trainer.save_dir)/'weights/last.pt'
    assert ckpt.is_file(),ckpt
    TRAINING_RESULTS[name]=dict(last_checkpoint=str(ckpt),training_seconds=elapsed,
                                peak_gpu_memory_GB=torch.cuda.max_memory_allocated()/2**30)
    (RUNS_DIR/'training.json').write_text(json.dumps(TRAINING_RESULTS,indent=2))
    del model
```

</details>

<details>
<summary>Cell 6 · Score the saved weights</summary>

```python
def box_iou_one_to_many(box, boxes):
    if len(boxes) == 0:
        return torch.zeros(0)
    x1 = torch.maximum(box[0], boxes[:, 0])
    y1 = torch.maximum(box[1], boxes[:, 1])
    x2 = torch.minimum(box[2], boxes[:, 2])
    y2 = torch.minimum(box[3], boxes[:, 3])
    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    area1 = (box[2]-box[0]).clamp(min=0) * (box[3]-box[1]).clamp(min=0)
    area2 = (boxes[:,2]-boxes[:,0]).clamp(min=0) * (boxes[:,3]-boxes[:,1]).clamp(min=0)
    return inter / (area1 + area2 - inter).clamp(min=1e-9)

def fixed_threshold_counts(pred_boxes, pred_scores, gt_boxes,
                           conf=CONF_THRESHOLD, iou_thr=IOU_THRESHOLD):
    keep = pred_scores >= conf
    boxes = pred_boxes[keep]
    scores = pred_scores[keep]
    order = torch.argsort(scores, descending=True)
    boxes = boxes[order]
    matched_gt = set()
    tp = 0
    fp = 0
    for box in boxes:
        ious = box_iou_one_to_many(box, gt_boxes)
        if len(ious) == 0:
            fp += 1
            continue
        # Find the best still-unmatched ground-truth box.
        ranked = torch.argsort(ious, descending=True)
        match = None
        for j in ranked.tolist():
            if float(ious[j]) >= iou_thr and j not in matched_gt:
                match = j
                break
        if match is None:
            fp += 1
        else:
            tp += 1
            matched_gt.add(match)
    fn = len(gt_boxes) - tp
    return tp, fp, fn

def evaluate_checkpoint(model_name, checkpoint):
    model = YOLO(str(checkpoint))
    metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox")
    total_tp = total_fp = total_fn = 0
    per_image_times = []

    # Warm-up (not included in timing)
    warm_path = VAL_ITEMS[0][0]
    for _ in range(3):
        _ = model.predict(str(warm_path), rect=False, imgsz=IMAGE_SIZE, conf=0.001,
                          max_det=MAX_DET, verbose=False, device=DEVICE)

    for image_path, gt_boxes in VAL_ITEMS:
        result = model.predict(
            str(image_path), rect=False, imgsz=IMAGE_SIZE, conf=0.001,
            max_det=MAX_DET, verbose=False, device=DEVICE
        )[0]
        # Use Ultralytics' measured inference component where available.
        if result.speed and "inference" in result.speed:
            per_image_times.append(float(result.speed["inference"]))

        if result.boxes is None or len(result.boxes) == 0:
            pred_boxes = torch.zeros((0, 4), dtype=torch.float32)
            pred_scores = torch.zeros((0,), dtype=torch.float32)
        else:
            pred_boxes = result.boxes.xyxy.detach().cpu().float()
            pred_scores = result.boxes.conf.detach().cpu().float()

        gt_boxes = gt_boxes.float()
        metric.update(
            [{
                "boxes": pred_boxes,
                "scores": pred_scores,
                "labels": torch.zeros(len(pred_boxes), dtype=torch.int64),
            }],
            [{
                "boxes": gt_boxes,
                "labels": torch.zeros(len(gt_boxes), dtype=torch.int64),
            }],
        )
        tp, fp, fn = fixed_threshold_counts(pred_boxes, pred_scores, gt_boxes)
        total_tp += tp; total_fp += fp; total_fn += fn

    m = metric.compute()
    precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0
    recall = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    mean_ms = float(np.mean(per_image_times)) if per_image_times else float("nan")
    fps = 1000.0 / mean_ms if mean_ms > 0 else float("nan")
    size_mb = Path(checkpoint).stat().st_size / (1024**2)

    row = {
        "Model": model_name,
        "AP50": float(m["map_50"]),
        "AP50-95": float(m["map"]),
        f"Precision@{CONF_THRESHOLD}": precision,
        f"Recall@{CONF_THRESHOLD}": recall,
        f"F1@{CONF_THRESHOLD}": f1,
        "Mean inference ms/image": mean_ms,
        "Approx inference FPS": fps,
        "Checkpoint MB": size_mb,
        "TP": total_tp, "FP": total_fp, "FN": total_fn,
    }
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return row

EVALUATION_ROWS = []
for model_name, info in TRAINING_RESULTS.items():
    EVALUATION_ROWS.append(evaluate_checkpoint(model_name, info["last_checkpoint"]))

RESULTS = pd.DataFrame(EVALUATION_ROWS).set_index("Model")
display(RESULTS.round(4))
```

</details>

<details>
<summary>Cell 10 · Train YOLO26m</summary>

```python
start_time = time.perf_counter()

train_results_26m = model_26m.train(
    data=str(DATA_YAML),
    project=str(YOLO26M_DIR),
    name="YOLO26m",
    device=0,
    **TRAIN_26M
)

torch.cuda.synchronize()

training_seconds_26m = time.perf_counter() - start_time

peak_memory_26m = (
    torch.cuda.max_memory_allocated() / 1024**3
)

SAVE_DIR_26M = Path(model_26m.trainer.save_dir)

CHECKPOINT_26M = SAVE_DIR_26M / "weights" / "last.pt"

assert CHECKPOINT_26M.exists(), "Checkpoint missing!"

TRAINING_INFO_26M = {
    "model": "YOLO26m",
    "last_checkpoint": str(CHECKPOINT_26M),
    "training_seconds": training_seconds_26m,
    "training_minutes": training_seconds_26m / 60,
    "peak_gpu_memory_GiB": peak_memory_26m
}

with open(YOLO26M_DIR / "training_info.json", "w") as f:
    json.dump(TRAINING_INFO_26M, f, indent=4)
```

</details>

<details>
<summary>Cell 11 · Score YOLO26m</summary>

```python
result_26m = evaluate_checkpoint(
    "YOLO26m",
    CHECKPOINT_26M
)

result_26m["Training minutes"] = training_seconds_26m / 60
result_26m["Peak GPU memory GiB"] = peak_memory_26m

RESULTS_26M = pd.DataFrame(
    [result_26m]
).set_index("Model")
```

</details>
