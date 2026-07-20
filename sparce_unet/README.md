# sparse_unet/ -- sparse convolutional U-Net for SemanticKITTI

This folder is meant to sit **inside your existing PointNet++ repo**
(`Pointnet_Pointnet2_pytorch/`), as a sibling to `models/`, `data_utils/`,
and `train_semseg.py`. It's a second architecture on the same data, for
a direct, apples-to-apples comparison against your PointNet++ result.

## Where this goes

```
Pointnet_Pointnet2_pytorch/          <- your existing repo root
    models/                          <- existing PointNet++ models
    data_utils/                      <- existing loaders (SemanticKITTIDataLoader.py etc.)
    train_semseg.py                  <- existing PointNet++ training script
    sparse_unet/                     <- PASTE THIS FOLDER HERE
        models/sparse_unet.py
        data_utils/voxel_dataset.py
        train.py
        requirements.txt
        README.md                    <- this file
    log/
        sem_seg/<run_name>/          <- existing PointNet++ checkpoints/logs
        sparse_unet/<run_name>/      <- this project's checkpoints/logs (created on first run)
```

Both `sparse_unet/` and the existing `train_semseg.py` read from the **same**
`D:/dataset/` on disk -- no separate download, no path duplication. If your
PointNet++ setup uses a different root, update `DATA_ROOT` at the top of
`sparse_unet/train.py` to match.

Note: `sparse_unet/models/` and `sparse_unet/data_utils/` are separate from
your existing top-level `models/`/`data_utils/` folders (Python resolves
imports relative to the script being run), so there's no naming collision --
you don't need to rename anything in your existing PointNet++ code.

## Why this architecture, in one paragraph

Your PointNet++ run got ~20% mIoU with most small classes (bicycle, person,
pole, ...) at 0.00 IoU -- caused by FPS sampling discarding ~96% of each
scan's points to hit a fixed 4096-point budget, deleting small objects in
the process. This sparse U-Net instead **voxelizes** the full scan (default
5cm grid) and keeps every occupied voxel -- no fixed point budget, so small
objects survive. See the project-level discussion for the full reasoning;
this README focuses on running it.

## Install

```bash
cd sparse_unet
pip install -r requirements.txt

# spconv ships prebuilt Windows wheels -- check your CUDA version first:
python -c "import torch; print(torch.version.cuda)"
# then install the matching wheel, e.g. for CUDA 12.1:
pip install spconv-cu121
```

## Run

From inside `sparse_unet/`:

```bash
python train.py --epoch 50 --voxel_size 0.05 --batch_size 4 --log_dir reproduce_run
```

Do a 2-epoch smoke test first to catch any issues quickly:
```bash
python train.py --epoch 2 --log_dir smoketest
```

Checkpoints: `log/sparse_unet/reproduce_run/checkpoints/best_model.pth`

## Comparing against your PointNet++ result

Your PointNet++ baseline (from `train_semseg.py`, epoch 50):

| Metric | Value |
|---|---|
| mIoU | 0.202 |
| Accuracy | 0.639 |
| Avg class acc | 0.251 |

Run this model for the same number of epochs, then compare:
1. Overall mIoU (expect a real jump, realistically 35-50% for this simplified
   4-level network -- not published SOTA numbers like Cylinder3D's ~65%,
   since this is a small from-scratch implementation, not a tuned one)
2. Per-class IoU side by side -- the interesting result is which classes
   move, not just the aggregate number. Expect `bicycle`, `person`, `pole`,
   `traffic-sign` to move off 0.00, since that's the specific failure this
   architecture targets.
3. Note the different "detail knob" each model exposes: PointNet++ controls
   detail via `--npoint`; this model controls it via `--voxel_size`. Same
   underlying tradeoff (detail vs. compute), different mechanism -- worth
   stating explicitly in a writeup.

## Honest limitations

- Voxel feature merging is simple (first point's intensity, majority-vote
  label per voxel) -- not a learned voxel encoder like VoxelNet/PointPillars
  use. Fine for this comparison, a natural next improvement.
- `batch_size` defaults lower (4) than PointNet++'s (16) since sparse
  tensors are memory-hungry differently -- reduce further if you hit OOM,
  or increase if you have headroom.
- `spatial_shape` in `models/sparse_unet.py` is a generous fixed bound; if
  spconv raises an out-of-bounds error on an unusually large scan, increase
  it there.
