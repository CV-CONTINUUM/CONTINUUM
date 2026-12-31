# When lower training loss gave us a worse detector

[Experiment history](../experiment_history.md) · [01a pilot](../../notebooks/01_pilot/01a_feasibility.ipynb) · [All epochs](../../results/history/ssdlite.csv)

Our first SSDLite run reached **3.70% AP50** after one epoch on 200 training frames. The pretrained detector reached **9.98%** on the same 100 validation frames. We checked whether we had lost useful weights, changed the metric or simply trained a model that worked best on familiar cameras.

AP50 measures detection quality at an overlap threshold of 0.50. Overlap is the area shared by the predicted and labelled boxes divided by the area they cover together. AP50–95 repeats that calculation at progressively stricter overlap thresholds.

## Did the two-class conversion lose the person weights?

The pilot copied tensors wherever their shapes matched. The output layer changed shape when we reduced the classes to person and background. We then copied the corresponding rows of the original classification layer explicitly. With the standard evaluation settings, this brought the initial AP50 to 9.69%, close to the pretrained 9.98%.

We also checked a warning about images with more than 100 detections. Raising the evaluation cap to 300 produced an invalid AP50–95 value of `-1` for every epoch. We restored the original cap of 100 and reproduced the pretrained score. We excluded those invalid AP50–95 values from comparisons.

| Evaluation cap | Pretrained AP50 | Pretrained AP50–95 | Interpretation |
|---|---:|---:|---|
| 100 | 9.98% | 2.89% | Initial reference |
| 300 | 9.98% | — | Invalid AP50–95 output |
| 100, restored | 9.98% | 2.89% | Reference reproduced |

## Would changing the training settings help?

For each variant we used 800 frames from cameras 02, 05, 10 and 11. We evaluated on 100 other frames from those cameras and 100 frames from camera 13. We started at 29.17% AP50 on the familiar cameras and 9.69% on camera 13.

| Variant | Learning rate | What changed | Best trained AP50 on 13 | Epoch | AP50 on familiar cameras at epoch 5 |
|---|---:|---|---:|---:|---:|
| V0 | 0.0003 | Standard fine-tuning | 6.46% | 1 | 42.25% |
| V1 | 0.0003 | Fixed batch normalization statistics | 5.05% | 3 | 41.48% |
| V2 | 0.0001 | Fixed batch normalization statistics | 6.25% | 2 | 40.04% |
| V3 | 0.0003 | Froze the backbone | 6.97% | 1 | 32.74% |

Each trained row uses the highest AP50 over epochs 1–5 on camera 13. The original code saved checkpoints by AP50–95, which can peak at a different epoch.

For V0, training loss fell from 3.36 at epoch 1 to 1.77 at epoch 5. Yet camera 13 AP50 fell from 9.69% before training to 4.64% at epoch 5. In the same run, AP50 on unseen frames from the training cameras rose from 29.17% to 42.25%. Loss alone would have hidden that difference.

## Would another camera or more training frames change the result?

- **Omit camera 11.** We trained on 600 frames from 02, 05 and 10, then evaluated 100 frames from 11. AP50 started at 52.52%, reached 53.68% at epoch 3 and finished at 53.26%. The difficulty of the camera and the training split both changed.
- **Train on all four cameras.** With 2,991 training frames, flips, scale changes and photometric augmentation, camera 13 AP50 went from 9.69% to 4.00% by epoch 5. This run changed several factors at once.

On the same 100 validation images, [YOLO11n scored 50.72% AP50 with its pretrained weights and 49.11% after the pilot epoch](../../results/history/pilot_detection.csv). That made the pretrained comparison worth keeping for both formal detectors. The later [camera study](../../notebooks/02_data/02A_5_camera_folds.ipynb) repeated the comparison across four cameras with YOLO26m.

## Original diagnostic code

Record **N77** is the executed [01a pilot](../../notebooks/01_pilot/01a_feasibility.ipynb). Record **N76** continues that session. Its first 11 code cells repeat the pilot, and cells 12–19 add the diagnostics reproduced below, including the failed metric change. The SSDLite reference came from cell 12 and was reproduced in cell 14. Cell 16 compared pretrained and trained YOLO11n.

The [source map](../../results/history/README.md#01a-source-map) counts code cells from one and skips Markdown. These excerpts depend on the pilot session.

<details>
<summary>Cell 12 · Pretrained SSDLite reference</summary>

```python
# Evaluate the original COCO-pretrained SSDLite
# on our MOT17 validation subset.

baseline_ssd = ssdlite320_mobilenet_v3_large(
    weights=SSDLite320_MobileNet_V3_Large_Weights.DEFAULT,
    score_thresh=0.001,
    detections_per_img=300,
    topk_candidates=400
).to(DEVICE)

baseline_metrics = ssd_validate(baseline_ssd)

print("Pretrained SSDLite baseline:")
print(json.dumps(baseline_metrics, indent=2))

del baseline_ssd
torch.cuda.empty_cache()
```

</details>

<details>
<summary>Cell 13 · Transfer the person weights and try a larger detection cap</summary>

```python
# CONTINUUM — SSDLite diagnostic experiment

# Increase the evaluation detection limit
def new_metric():
    return MeanAveragePrecision(
        box_format="xyxy",
        iou_type="bbox",
        max_detection_thresholds=[1, 10, 300]
    )


# Preserve pretrained background and person weights
def build_ssd_person_init():
    weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT

    coco = ssdlite320_mobilenet_v3_large(weights=weights)
    net = build_ssd(pretrained=False)

    source = coco.state_dict()
    own = net.state_dict()

    shared = {
        k: v for k, v in source.items()
        if k in own and v.shape == own[k].shape
    }

    net.load_state_dict(shared, strict=False)

    person_idx = weights.meta["categories"].index("person")

    old_head = coco.head.classification_head
    new_head = net.head.classification_head
    n_classes = old_head.num_columns

    with torch.no_grad():
        for old_block, new_block in zip(
            old_head.module_list, new_head.module_list
        ):
            src = old_block[-1]
            dst = new_block[-1]

            w = src.weight.reshape(
                -1, n_classes, *src.weight.shape[1:]
            )
            b = src.bias.reshape(-1, n_classes)

            dst.weight.copy_(
                w[:, [0, person_idx]].reshape_as(dst.weight)
            )
            dst.bias.copy_(
                b[:, [0, person_idx]].reshape_as(dst.bias)
            )

    print("Pretrained person/background weights transferred.")
    return net


# Reproducibility
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# Sample 800 training images, without touching the test set
diagnostic_data = PilotDataset("train")
diagnostic_data.rows = [
    {
        "image": str(image_path(sid, f)),
        "boxes": boxes_for(sid, f)
    }
    for sid in TRAIN_IDS
    for f in sample_evenly(META[sid]["length"], 200)
]

diagnostic_loader = DataLoader(
    diagnostic_data,
    batch_size=8,
    shuffle=True,
    num_workers=2,
    drop_last=True,
    collate_fn=collate,
    generator=torch.Generator().manual_seed(SEED)
)

print("Training images:", len(diagnostic_data))

# Evaluate the original COCO model under the new metric
baseline = ssdlite320_mobilenet_v3_large(
    weights=SSDLite320_MobileNet_V3_Large_Weights.DEFAULT,
    score_thresh=0.001,
    detections_per_img=300,
    topk_candidates=400
).to(DEVICE)

print("COCO baseline:", ssd_validate(baseline))

del baseline
torch.cuda.empty_cache()

# Initialize the improved two-class model
net = build_ssd_person_init().to(DEVICE)

initial_metrics = ssd_validate(net)
print("Before fine-tuning:", initial_metrics)

optimizer = torch.optim.AdamW(
    net.parameters(),
    lr=0.0003,
    weight_decay=0.0001
)

history = []
best_ap = -1.0
diagnostic_dir = RUN_DIR / "ssd_diagnostic"
diagnostic_dir.mkdir(exist_ok=True)

# Five-epoch diagnostic training
for epoch in range(5):
    net.train()
    losses = []
    start = time.perf_counter()

    for images, targets in diagnostic_loader:
        images = [x.to(DEVICE) for x in images]
        targets = [
            {k: v.to(DEVICE) for k, v in t.items()}
            for t in targets
        ]

        optimizer.zero_grad(set_to_none=True)

        loss = sum(net(images, targets).values())

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")

        loss.backward()
        optimizer.step()

        losses.append(loss.item())

    torch.cuda.synchronize()
    train_seconds = time.perf_counter() - start

    metrics = ssd_validate(net)

    row = {
        "epoch": epoch + 1,
        "train_loss": float(np.mean(losses)),
        "train_seconds": train_seconds,
        **metrics
    }

    history.append(row)
    print(json.dumps(row, indent=2))

    if metrics["AP50_95"] > best_ap:
        best_ap = metrics["AP50_95"]

        torch.save({
            "model": net.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch + 1,
            "metrics": metrics,
            "initialization": "COCO_person_background"
        }, diagnostic_dir / "best.pth")

    pd.DataFrame(history).to_csv(
        diagnostic_dir / "history.csv",
        index=False
    )

print("\nFINAL DIAGNOSTIC RESULTS")
display(pd.DataFrame(history))

del net
torch.cuda.empty_cache()
```

</details>

<details>
<summary>Cell 14 · Restore the standard metric and reproduce the baseline</summary>

```python
# Restore standard COCO evaluation

def new_metric():
    metric = MeanAveragePrecision(
        box_format="xyxy",
        iou_type="bbox",
        max_detection_thresholds=[1, 10, 100]
    )
    return metric

baseline_ssd = ssdlite320_mobilenet_v3_large(
    weights=SSDLite320_MobileNet_V3_Large_Weights.DEFAULT,
    score_thresh=0.001,
    detections_per_img=300,
    topk_candidates=400
).to(DEVICE)

fixed_baseline = ssd_validate(baseline_ssd)

print("Corrected baseline:", fixed_baseline)

assert abs(fixed_baseline["AP50"] - 0.0998036) < 0.002
assert abs(fixed_baseline["AP50_95"] - 0.0288727) < 0.002

print("PASS: Original baseline reproduced.")

del baseline_ssd
torch.cuda.empty_cache()
```

</details>

<details>
<summary>Cell 15 · Compare V0 to V3 on two evaluation samples</summary>

```python
# CONTINUUM — Controlled SSDLite diagnostics

import torch.nn as nn

# Release the previous optimizer's GPU memory
globals().pop("optimizer", None)
torch.cuda.empty_cache()

def seed_all():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


# 1. Fixed training and held-out training-scene subsets

train_rows = []
scene_rows = []

for sid in TRAIN_IDS:
    length = META[sid]["length"]
    selected_frames = sample_evenly(length, 200)

    remaining = [
        f for f in range(1, length + 1)
        if f not in set(selected_frames)
    ]

    evaluation_frames = [
        remaining[i]
        for i in np.linspace(
            0, len(remaining) - 1, 25, dtype=int
        )
    ]

    for frames, destination in [
        (selected_frames, train_rows),
        (evaluation_frames, scene_rows)
    ]:
        for f in frames:
            destination.append({
                "image": str(image_path(sid, f)),
                "boxes": boxes_for(sid, f),
                "sequence": sid,
                "frame": int(f)
            })

train_data = PilotDataset("train")
train_data.rows = train_rows

scene_data = PilotDataset("train")
scene_data.rows = scene_rows

assert len(train_data) == 800
assert len(scene_data) == 100

train_keys = {
    (r["sequence"], r["frame"]) for r in train_rows
}
scene_keys = {
    (r["sequence"], r["frame"]) for r in scene_rows
}

assert train_keys.isdisjoint(scene_keys)

scene_loader = DataLoader(
    scene_data,
    batch_size=8,
    shuffle=False,
    num_workers=2,
    collate_fn=collate
)

print("Training images:", len(train_data))
print("Training-scene evaluation:", len(scene_data))
print("Validation images:", len(VAL_LOADER.dataset))
print("Test set remains untouched.")


# 2. Shared evaluation function

def evaluate_detector(model, loader):
    model.eval()
    metric = new_metric()

    with torch.inference_mode():
        for images, targets in loader:
            predictions = model(
                [x.to(DEVICE) for x in images]
            )

            filtered = []
            for p in predictions:
                keep = p["labels"] == 1
                filtered.append({
                    k: p[k][keep].detach().cpu()
                    for k in ("boxes", "scores", "labels")
                })

            metric.update(
                filtered, targets_cpu(targets)
            )

    results = metric_summary(metric)

    assert all(
        np.isfinite(v) and 0 <= v <= 1
        for v in results.values()
    ), f"Invalid metrics: {results}"

    return results


def evaluate_both(model):
    val = evaluate_detector(model, VAL_LOADER)
    scene = evaluate_detector(model, scene_loader)

    return {
        **{f"val_{k}": v for k, v in val.items()},
        **{f"scene_{k}": v for k, v in scene.items()}
    }


# 3. Experimental configurations

VARIANTS = [
    {"name": "V0", "lr": 3e-4,
     "freeze_bn": False, "freeze_backbone": False},

    {"name": "V1", "lr": 3e-4,
     "freeze_bn": True, "freeze_backbone": False},

    {"name": "V2", "lr": 1e-4,
     "freeze_bn": True, "freeze_backbone": False},

    {"name": "V3", "lr": 3e-4,
     "freeze_bn": False, "freeze_backbone": True}
]

OUT = RUN_DIR / "ssd_controlled_variants"
OUT.mkdir(parents=True, exist_ok=True)

pd.DataFrame(train_rows).to_json(
    OUT / "training_manifest.json", orient="records"
)
pd.DataFrame(scene_rows).to_json(
    OUT / "scene_evaluation_manifest.json", orient="records"
)

all_history = []


# 4. Run independent experiments

for cfg in VARIANTS:

    seed_all()
    name = cfg["name"]

    print("\n" + "=" * 50)
    print("RUNNING:", cfg)
    print("=" * 50)

    model = build_ssd_person_init().to(DEVICE)

    if cfg["freeze_backbone"]:
        model.backbone.requires_grad_(False)

    loader = DataLoader(
        train_data,
        batch_size=8,
        shuffle=True,
        num_workers=2,
        drop_last=True,
        collate_fn=collate,
        generator=torch.Generator().manual_seed(SEED)
    )

    opt = torch.optim.AdamW(
        [p for p in model.parameters()
         if p.requires_grad],
        lr=cfg["lr"],
        weight_decay=1e-4
    )

    run_dir = OUT / name
    run_dir.mkdir(exist_ok=True)

    initial = evaluate_both(model)

    history = [{
        "variant": name,
        "epoch": 0,
        "train_loss": None,
        **initial
    }]

    print("Initial metrics:", initial)

    best_ap = -float("inf")

    for epoch in range(1, 6):

        model.train()

        if cfg["freeze_bn"]:
            for module in model.modules():
                if isinstance(
                    module, nn.modules.batchnorm._BatchNorm
                ):
                    module.eval()

        if cfg["freeze_backbone"]:
            model.backbone.eval()

        losses = []

        torch.cuda.synchronize()
        start = time.perf_counter()

        for images, targets in loader:
            images = [x.to(DEVICE) for x in images]

            targets = [
                {k: v.to(DEVICE) for k, v in t.items()}
                for t in targets
            ]

            opt.zero_grad(set_to_none=True)

            loss = sum(model(images, targets).values())

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss")

            loss.backward()
            opt.step()
            losses.append(loss.item())

        torch.cuda.synchronize()
        seconds = time.perf_counter() - start

        metrics = evaluate_both(model)

        row = {
            "variant": name,
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "train_seconds": seconds,
            **metrics
        }

        history.append(row)
        print(json.dumps(row, indent=2))

        state = {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "epoch": epoch,
            "config": cfg,
            "metrics": metrics
        }

        torch.save(state, run_dir / "last.pth")

        if metrics["val_AP50_95"] > best_ap:
            best_ap = metrics["val_AP50_95"]
            torch.save(state, run_dir / "best.pth")

        pd.DataFrame(history).to_csv(
            run_dir / "history.csv", index=False
        )

    all_history.extend(history)

    pd.DataFrame(all_history).to_csv(
        OUT / "all_variants.csv", index=False
    )

    del state, model, opt
    torch.cuda.empty_cache()


# 5. Compare the best fine-tuned checkpoints

results = pd.DataFrame(all_history)
trained = results[results.epoch > 0]

best = trained.loc[
    trained.groupby("variant")["val_AP50_95"].idxmax()
]

print("\nBEST CHECKPOINT PER VARIANT")
display(best)

best.to_csv(OUT / "best_variants.csv", index=False)


# 6. Plot learning curves

for metric in [
    "train_loss",
    "val_AP50",
    "val_AP50_95",
    "scene_AP50"
]:
    plt.figure(figsize=(9, 4))

    for name, group in results.groupby("variant"):
        plt.plot(
            group.epoch, group[metric],
            marker="o", label=name
        )

    plt.xlabel("Epoch")
    plt.ylabel(metric)
    plt.title(metric)
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUT / f"{metric}.png", dpi=150)
    plt.show()

print("Results saved to:", OUT)
```

</details>

<details>
<summary>Cell 16 · Check YOLO11n against its pretrained weights</summary>

```python
# CONTINUUM — YOLO zero-shot comparison

def evaluate_yolo(weights, loader):
    model = YOLO(str(weights))
    metric = new_metric()

    for images, targets in loader:
        pil_images = [
            torchvision.transforms.functional.to_pil_image(im)
            for im in images
        ]

        results = model.predict(
            pil_images,
            imgsz=640,
            conf=0.001,
            max_det=300,
            classes=[0],
            device=0,
            verbose=False
        )

        predictions = [
            {
                "boxes": r.boxes.xyxy.cpu(),
                "scores": r.boxes.conf.cpu(),
                "labels": torch.ones(
                    len(r.boxes), dtype=torch.int64
                )
            }
            for r in results
        ]

        metric.update(predictions, targets_cpu(targets))

    scores = metric_summary(metric)

    assert all(
        np.isfinite(v) and 0 <= v <= 1
        for v in scores.values()
    ), scores

    del model
    torch.cuda.empty_cache()

    return scores


yolo_comparison = pd.DataFrame([
    {
        "model": "YOLO11n COCO baseline",
        **evaluate_yolo("yolo11n.pt", VAL_LOADER)
    },
    {
        "model": "YOLO11n fine-tuned",
        **evaluate_yolo(YOLO_BEST, VAL_LOADER)
    }
])

display(yolo_comparison)

yolo_comparison.to_csv(
    RUN_DIR / "yolo_baseline_comparison.csv",
    index=False
)
```

</details>

<details>
<summary>Cell 17 · Set up the camera and augmentation experiments</summary>

```python
# CONTINUUM — Final SSD diagnostics

from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode

DIAG_OUT = RUN_DIR / "ssd_final_diagnostics"
DIAG_OUT.mkdir(parents=True, exist_ok=True)


def make_rows(sequence_ids, per_sequence=None):
    rows = []

    for sid in sequence_ids:
        length = META[sid]["length"]

        frames = (
            range(1, length + 1)
            if per_sequence is None
            else sample_evenly(length, per_sequence)
        )

        for f in frames:
            rows.append({
                "image": str(image_path(sid, f)),
                "boxes": boxes_for(sid, f),
                "sequence": sid,
                "frame": int(f)
            })

    return rows


class DiagnosticDataset(Dataset):

    def __init__(self, rows, augment=False):
        self.rows = rows
        self.augment = augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]

        image = TF.to_tensor(
            Image.open(row["image"]).convert("RGB")
        )

        boxes = torch.tensor(
            row["boxes"], dtype=torch.float32
        ).reshape(-1, 4)

        h, w = image.shape[-2:]

        if self.augment:

            # Horizontal flip, including bounding boxes
            if random.random() < 0.5:
                image = TF.hflip(image)
                boxes[:, [0, 2]] = (
                    w - boxes[:, [2, 0]]
                )

            # Scale jitter around image centre
            if random.random() < 0.7:
                scale = random.uniform(0.8, 1.2)

                image = TF.affine(
                    image,
                    angle=0,
                    translate=[0, 0],
                    scale=scale,
                    shear=[0.0, 0.0],
                    interpolation=InterpolationMode.BILINEAR,
                    fill=0.45
                )

                boxes[:, [0, 2]] = (
                    (boxes[:, [0, 2]] - w / 2)
                    * scale + w / 2
                )
                boxes[:, [1, 3]] = (
                    (boxes[:, [1, 3]] - h / 2)
                    * scale + h / 2
                )

            # Moderate photometric augmentation
            image = TF.adjust_brightness(
                image, random.uniform(0.85, 1.15)
            )
            image = TF.adjust_contrast(
                image, random.uniform(0.85, 1.15)
            )
            image = TF.adjust_saturation(
                image, random.uniform(0.85, 1.15)
            )

        # Clip boxes and remove invalid annotations
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, h)

        keep = (
            (boxes[:, 2] - boxes[:, 0] > 1)
            & (boxes[:, 3] - boxes[:, 1] > 1)
        )

        boxes = boxes[keep]

        return image, {
            "boxes": boxes,
            "labels": torch.ones(
                len(boxes), dtype=torch.int64
            )
        }


def make_loader(rows, training=False, augment=False):
    return DataLoader(
        DiagnosticDataset(rows, augment=augment),
        batch_size=8,
        shuffle=training,
        num_workers=2,
        collate_fn=collate,
        drop_last=False,
        generator=torch.Generator().manual_seed(SEED)
    )


def run_ssd_diagnostic(
    name,
    train_rows,
    evaluation_loader,
    epochs=5,
    augment=False
):
    seed_all()

    run_dir = DIAG_OUT / name
    run_dir.mkdir(exist_ok=True)

    train_loader = make_loader(
        train_rows,
        training=True,
        augment=augment
    )

    print("\nEXPERIMENT:", name)
    print("Training images:", len(train_rows))
    print("Evaluation images:", len(evaluation_loader.dataset))
    print("Augmentation:", augment)

    # Original COCO baseline
    original = ssdlite320_mobilenet_v3_large(
        weights=SSDLite320_MobileNet_V3_Large_Weights.DEFAULT,
        score_thresh=0.001,
        detections_per_img=300,
        topk_candidates=400
    ).to(DEVICE)

    baseline = evaluate_detector(
        original, evaluation_loader
    )

    print("COCO baseline:", baseline)

    del original
    torch.cuda.empty_cache()

    # Adapted pretrained model
    model = build_ssd_person_init().to(DEVICE)

    initial = evaluate_detector(
        model, evaluation_loader
    )

    print("Transferred initialization:", initial)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=1e-4
    )

    history = [{
        "epoch": 0,
        "train_loss": None,
        **initial
    }]

    best_ap = -float("inf")

    for epoch in range(1, epochs + 1):

        model.train()

        # Same BatchNorm strategy as V2
        for module in model.modules():
            if isinstance(
                module, nn.modules.batchnorm._BatchNorm
            ):
                module.eval()

        losses = []

        torch.cuda.synchronize()
        start = time.perf_counter()

        for step, (images, targets) in enumerate(
            train_loader, 1
        ):
            images = [x.to(DEVICE) for x in images]

            targets = [
                {k: v.to(DEVICE) for k, v in t.items()}
                for t in targets
            ]

            opt.zero_grad(set_to_none=True)

            loss = sum(model(images, targets).values())

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss")

            loss.backward()
            opt.step()

            losses.append(loss.item())

            if step % 100 == 0:
                print(
                    f"Epoch {epoch} | "
                    f"Step {step}/{len(train_loader)}"
                )

        torch.cuda.synchronize()
        seconds = time.perf_counter() - start

        metrics = evaluate_detector(
            model, evaluation_loader
        )

        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "train_seconds": seconds,
            **metrics
        }

        history.append(row)
        print(json.dumps(row, indent=2))

        state = {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "epoch": epoch,
            "metrics": metrics,
            "augmentation": augment,
            "lr": 1e-4
        }

        torch.save(state, run_dir / "last.pth")

        if metrics["AP50_95"] > best_ap:
            best_ap = metrics["AP50_95"]
            torch.save(state, run_dir / "best.pth")

        pd.DataFrame(history).to_csv(
            run_dir / "history.csv", index=False
        )

    results = pd.DataFrame(history)

    summary = {
        "coco_baseline": baseline,
        "initialization": initial,
        "best_finetuned": results[
            results.epoch > 0
        ].sort_values(
            "AP50_95", ascending=False
        ).iloc[0].to_dict()
    }

    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    display(results)

    del state, model, opt
    torch.cuda.empty_cache()

    return results, summary
```

</details>

<details>
<summary>Cell 18 · Exclude camera 11 from training</summary>

```python
# Leave-one-scene-out diagnostic
# Sequence 11 must not be included in training.

loo_train = make_rows(
    ["02", "05", "10"],
    per_sequence=200
)

loo_eval = make_rows(
    ["11"],
    per_sequence=100
)

assert len(loo_train) == 600
assert len(loo_eval) == 100

assert {r["sequence"] for r in loo_train}.isdisjoint(
    {r["sequence"] for r in loo_eval}
)

loo_loader = make_loader(loo_eval)

loo_results, loo_summary = run_ssd_diagnostic(
    name="leave_scene_11_out",
    train_rows=loo_train,
    evaluation_loader=loo_loader,
    epochs=5,
    augment=False
)
```

</details>

<details>
<summary>Cell 19 · Train on the complete augmented split</summary>

```python
# Full training split with augmentation

full_train_rows = make_rows(TRAIN_IDS)

assert len(full_train_rows) == 2991

assert {r["sequence"] for r in full_train_rows}.isdisjoint(
    set(VAL_IDS) | set(LOCKED_TEST_IDS)
)

full_results, full_summary = run_ssd_diagnostic(
    name="full_dataset_augmented",
    train_rows=full_train_rows,
    evaluation_loader=VAL_LOADER,
    epochs=5,
    augment=True
)
```

</details>
