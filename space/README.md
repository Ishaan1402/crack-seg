---
title: crack-seg v3 demo
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.44.0
app_file: app.py
pinned: false
python_version: "3.10"
hardware: zero-a10g
license: apache-2.0
short_description: Try the crack-seg U-Net v3 on your own bridge photos
tags:
  - pytorch
  - unet
  - image-segmentation
  - bridge-inspection
  - uav
---

# crack-seg v3 demo

Upload a bridge photo and get a pixel-level crack mask from the `unet_v3.pth`
checkpoint (U-Net with squeeze-and-excitation blocks, 7.87M params).

## How it works

Images larger than the 448 px training patch are split into overlapping tiles
(50% overlap), run through the model in batches, and blended back with a
Gaussian weight map so seams are invisible.

## What you get

- **Detected cracks** — pixel-level mask overlay
- **Density heatmap** — localized crack density per 64 px cell (blue → red)
- **Inspection stats** — crack area, crack density level, region count,
  largest region, max local density, and mean detection confidence

The density level (low / moderate / high) is a simple threshold on the
densest 64 px cell. It is not a calibrated structural or safety assessment.
- **Inspection report** — a downloadable side-by-side snapshot (original /
  mask / heatmap with a stats header), ready to attach to an inspection record

The bundled examples cover a UAV bridge photo and two close-up concrete
crack images (samples from the DeepCrack dataset).

## Limits

- Up to 8192 px per side, so 4K and 8K (7680×4320) photos work.
- This Space runs on free ZeroGPU hardware, so daily GPU time is shared:
  about 5 minutes per day for logged-in free accounts and 2 minutes for
  anonymous visitors. Large images consume more time than small ones.

## Source

Code: [Ishaan1402/crack-seg](https://github.com/Ishaan1402/crack-seg) · Model
card: [ishaan1402/crack-seg](https://huggingface.co/ishaan1402/crack-seg)
