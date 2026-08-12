# Livestock Detection, Segmentation and Tracking

An end-to-end computer vision pipeline: detect animals with YOLOv8, segment them at pixel level with the
Segment Anything Model, and maintain identity across video frames with DeepSORT.

## Problem

Precision livestock farming needs per-animal monitoring — counting, movement and behaviour over time.
Bounding boxes alone are insufficient when animals cluster, overlap and occlude each other, which is the
normal state of a pen.

## Pipeline

```
video/image  ->  YOLOv8 detection  ->  SAM segmentation  ->  DeepSORT tracking  ->  per-animal tracks
```

1. **Detection** — YOLOv8 trained on a custom-annotated dataset
2. **Segmentation** — Segment Anything Model (SAM) promoted by YOLO boxes, giving pixel-accurate masks
   instead of rectangles
3. **Tracking** — DeepSORT maintains consistent IDs across frames

## Method

- Custom dataset annotation via Roboflow with bounding boxes
- Preprocessing: image resizing, normalisation, **class balancing**
- Hyperparameter tuning across learning rate, batch size and epoch count
- Iterative refinement driven by **false positive and false negative analysis** — inspect failures,
  correct annotations, retrain
- Robustness checked across varying lighting, occlusion levels and animal orientations
- Inference implemented for both single images and video streams

## Attribution

**DeepSORT is not my work.** The tracker is [`nwojke/deep_sort`](https://github.com/nwojke/deep_sort),
licensed **GPL-3.0**, and is used here as a dependency — it is deliberately not vendored into this
repository. The Segment Anything Model is Meta AI's. My contribution is the detection training, the
dataset work, and the integration of the three components into a working pipeline.

Install DeepSORT separately if you want to run the tracking stage.

## Limitations

- Single-site dataset; generalisation to other pens, breeds and camera angles is untested
- Identity switches still occur under heavy occlusion, which is the standard DeepSORT failure mode
- SAM inference is slow and this pipeline is not real-time on commodity hardware
- No quantitative tracking metrics (MOTA/IDF1) computed — evaluation is detection-level and qualitative
- Dataset is not redistributed here

## Stack

Ultralytics YOLOv8, Segment Anything Model, DeepSORT, OpenCV, PyTorch, NumPy

## Running it

`Yolov8_detection.ipynb` covers detection and segmentation.
`IDz_Yolov8.ipynb` covers identity tracking.
