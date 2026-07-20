# PointNet++ vs. Sparse Convolutional U-Net: SemanticKITTI Segmentation

Comparing a classic point-based architecture (PointNet++) against a modern
voxel-based sparse convolutional U-Net on identical SemanticKITTI data, to
answer a concrete question: **does keeping every point in a LiDAR scan,
instead of subsampling to a fixed budget, actually matter for segmentation
quality?**

## TL;DR

| Metric | PointNet++ (50 epochs) | Sparse U-Net (25 epochs) |
|---|---|---|
| mIoU | 0.202 | **0.409** |
| Accuracy | 0.639 | **0.811** |

**The middle panel below is not a rendering bug.** It's what PointNet++
actually "sees" after farthest-point sampling reduces a ~100k-point scan
down to a fixed 4096-point budget — roads, buildings, and vegetation
largely disappear. The sparse U-Net (right) voxelizes the full scan
instead, keeping every occupied cell, and recovers a scene nearly
identical to ground truth.

![comparison](comparison_scan_000092.png)

## The diagnosis

PointNet++ needs a fixed, small point count to fit its architecture, and
gets there via farthest-point sampling (FPS) on the whole scan. A
SemanticKITTI scan has 100k+ points; keeping 4096 means discarding **~96%**
of every scan. Small/rare objects (a pedestrian, a pole, a cyclist) have a
real chance of losing every single point in that process — not blurred,
just gone. That's visible directly in per-class IoU:

| Class | PointNet++ | Sparse U-Net |
|---|---|---|
| person | 0.001 | **0.400** |
| bicyclist | 0.003 | **0.542** |
| pole | 0.087 | **0.502** |
| traffic-sign | 0.050 | **0.297** |
| bicycle | 0.000 | **0.077** |
| car | 0.508 | **0.784** |
| road | 0.609 | **0.818** |

## The fix: voxelization instead of subsampling

The sparse U-Net discretizes the full scan onto a 5cm voxel grid and keeps
every occupied cell — no fixed point budget, so nothing gets deleted
outright. It only loses a little local precision (nearby points merging
into one voxel), which is a much smaller cost than PointNet++'s "throw
away 96% of the scene" bottleneck. Sparse convolution (`spconv`) keeps
this efficient by only computing on occupied voxels, skipping the >99%
empty space typical of outdoor LiDAR scans.

Architecture: 4-level encoder-decoder (U-Net shape) with submanifold and
strided sparse 3D convolutions, skip connections between matching
resolutions. See `sparse_unet/models/sparse_unet.py` for the implementation
and inline explanation of each operator.

## Repository structure

```
Pointnet_Pointnet2_pytorch/
    models/, data_utils/, train_semseg.py   # PointNet++ baseline
    sparse_unet/                            # sparse-conv U-Net, this comparison
        models/sparse_unet.py
        data_utils/voxel_dataset.py
        train.py, eval.py
        README.md                           # setup + install details
```

## Honest limitations

- Simplified voxel feature merging (majority-vote label per voxel), not a
  learned voxel encoder (VoxelNet/PointPillars-style)
- No test-time augmentation, no multi-scan aggregation
- Small, from-scratch implementation (4 levels, 32 base channels) --
  published sparse-conv methods (Cylinder3D, MinkowskiNet) reach 55-65%
  mIoU with more engineering and training budget; this project's goal was
  demonstrating *why* the architecture family matters, not chasing SOTA.

## Setup

See `sparse_unet/README.md` for install (including Windows-compatible
`spconv` wheels) and how to reproduce both runs.
