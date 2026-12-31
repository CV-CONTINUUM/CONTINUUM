# Methods and credits

[Home](../README.md) · [Notebook guide](notebooks.md) · [Tables](../results/README.md)

## Data

We used the annotated training split of [MOT17](https://motchallenge.net/data/MOT17/). MOT17 includes alternate detector versions of the same footage. Counting these as independent videos would repeat images. We used a single copy per sequence and the ground-truth annotations. Marked class-1 annotations define the pedestrian target. The evaluation handles designated distractors separately.

| Role | Scenes | Frames |
|---|---|---:|
| Training | 02, 05, 10, 11 | 2,991 |
| Validation | 13 | 750 |
| Internal testing | 04, 09 | 1,575 |

**MOT17 credit and use.** P. Dendorfer et al., [MOTChallenge: A Benchmark for Single-Camera Multiple Target Tracking](https://arxiv.org/abs/2010.07548), International Journal of Computer Vision 129, 845–881 (2021). The [MOT17 archive](https://motchallenge.net/data/MOT17/) lists [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/) for the dataset. This licence requires attribution, limits use to non-commercial purposes and requires shared adaptations to retain the licence. Additional source terms may apply to individual sequences. We do not redistribute the images, annotations or supplied detections.

**MOT20 credit and use.** P. Dendorfer et al., [MOT20: A benchmark for multi object tracking in crowded scenes](https://arxiv.org/abs/2003.09003) (2020). We used the four annotated training sequences in [02A.4](../notebooks/02_data/02A_4_mot20_scaling.ipynb). The [official archive](https://motchallenge.net/data/MOT20/) lists [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/), with attribution, non-commercial use and share-alike terms for adaptations. Additional source conditions may apply. The repository contains aggregate scores and counts. Obtain the footage and annotations from MOTChallenge.

## Models and metrics

- [Ultralytics](https://github.com/ultralytics/ultralytics) provided the YOLO models. Y3 and Y11 denote configurations of the same detector family. Z960 is the pretrained reference.
- [Torchvision](https://github.com/pytorch/vision) provided Faster R-CNN with MobileNetV3 Large and a feature pyramid. The two-class model transferred person and background parameters before tuning.
- The formal trajectory study used [Supervision](https://github.com/roboflow/supervision) ByteTrack and [TrackEval](https://github.com/JonathonLuiten/TrackEval). The Studio viewer uses the Ultralytics implementation. A Studio run on new footage is a demonstration, not a replication of the evaluation pipeline.
- [COCO evaluation](https://github.com/cocodataset/cocoapi) provides the AP calculations. AP50 uses IoU 0.50. AP50–95 averages AP over thresholds 0.50 to 0.95. The 0.25 precision, recall and F1 columns describe a particular confidence threshold. HOTA measures detection and association together. IDF1 measures identity consistency.
- B0 leaves gaps empty, B1 extends observed velocity, B2 uses a Kalman estimate and M1 interpolates tracks with matching endpoints. M1 needs a later observation. Hold refers to the last observed count.
- The validation-only [RIFE](https://github.com/hzwer/ECCV2022-RIFE) branch synthesizes missing images from both endpoints. Two runs produced different raw detector outputs on the synthesized frames. The predefined exact-match condition failed. The cause remains unresolved. No RIFE result is presented for 04 or 09.

## Limits on interpretation

Three masks on a single video can overlap. They are not independent cameras. A direction check on two scenes does not establish a general performance improvement. The display rule can hide a large share of real people. The six-step limit lasts 0.24 seconds at 25 fps and 0.20 seconds at 30 fps.

The 25%, 50% and 100% frame experiments use nested subsets of the same four cameras. At a fixed epoch the smaller subsets get fewer optimizer updates. The Y11 full-data score was reused from another session. Use the update counts in the frame curve when interpreting small differences.

## AI assistance

ChatGPT assisted with experimental planning, notebook implementation and debugging, checks on saved results, explanations and repository preparation. Claude reviewed code and experiment records and helped identify limitations in the interpretation. This summary describes the assistance used for the research materials. Original execution records are retained separately.
