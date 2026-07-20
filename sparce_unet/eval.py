"""Evaluate a trained SparseUNet checkpoint on the full SemanticKITTI val split.

Inference-only version of run_epoch from train.py (no backward pass), with
a per-class confusion matrix so we can print a PointNet++-style IoU table
(see train_semseg.py's eval block at the repo root) for direct comparison.

Usage (run from the sparse_unet/ folder):
    python eval.py --log_dir reproduce_run --voxel_size 0.05
"""

import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

from data_utils.voxel_dataset import VoxelizedSemanticKITTI, sparse_collate, NUM_CLASSES
from models.sparse_unet import SparseUNet

DATA_ROOT = "D:/dataset/"

# Same class list/order as classes in train_semseg.py (PointNet++), so the
# printed table lines up with that model's output.
classes = ['unlabeled', 'car', 'bicycle', 'motorcycle', 'truck', 'other-vehicle',
           'person', 'bicyclist', 'motorcyclist', 'road', 'parking', 'sidewalk',
           'other-ground', 'building', 'fence', 'vegetation', 'trunk', 'terrain',
           'pole', 'traffic-sign']
seg_label_to_cat = {i: cat for i, cat in enumerate(classes)}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, default=DATA_ROOT)
    p.add_argument("--voxel_size", type=float, default=0.05)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--base_channels", type=int, default=32)
    p.add_argument("--log_dir", type=str, default="reproduce_run")
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--max_scans", type=int, default=None,
                    help="cap number of val scans, for a quick smoke test")
    return p.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_path = f"log/sparse_unet/{args.log_dir}/checkpoints/best_model.pth"
    print(f"Device: {device} | checkpoint: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location=device)
    print(f"Checkpoint mIoU (recorded at save time): {checkpoint.get('miou'):.4f}")

    val_ds = VoxelizedSemanticKITTI("valid", args.data_root, args.voxel_size,
                                    max_scans=args.max_scans)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, collate_fn=sparse_collate)

    model = SparseUNet(in_channels=1, num_classes=NUM_CLASSES,
                       base_channels=args.base_channels).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    total_seen_class = [0 for _ in range(NUM_CLASSES)]
    total_correct_class = [0 for _ in range(NUM_CLASSES)]
    total_iou_deno_class = [0 for _ in range(NUM_CLASSES)]
    labelweights = np.zeros(NUM_CLASSES)
    total_correct = 0
    total_seen = 0

    with torch.no_grad():
        for i, batch in enumerate(val_loader):
            coords = batch["coords"].to(device)
            feats = batch["feats"].to(device)
            labels = batch["labels"].to(device)
            batch_size = int(coords[:, 0].max().item()) + 1

            logits = model(coords, feats, batch_size)
            pred = logits.argmax(dim=1).cpu().numpy()
            target = labels.cpu().numpy()

            total_correct += np.sum(pred == target)
            total_seen += target.shape[0]

            tmp, _ = np.histogram(target, bins=range(NUM_CLASSES + 1))
            labelweights += tmp

            for l in range(NUM_CLASSES):
                total_seen_class[l] += np.sum(target == l)
                total_correct_class[l] += np.sum((pred == l) & (target == l))
                total_iou_deno_class[l] += np.sum((pred == l) | (target == l))

            if (i + 1) % 20 == 0:
                print(f"  [{i + 1}/{len(val_loader)}] batches done")

    labelweights = labelweights.astype(np.float32) / np.sum(labelweights.astype(np.float32))

    # Ignore class 0 ("unlabeled") when averaging, same as train.py's compute_iou
    # (ignore_index=0) and as SemanticKITTI's own evaluation convention.
    per_class_iou = np.array(total_correct_class) / (np.array(total_iou_deno_class, dtype=float) + 1e-6)
    mIoU = np.mean(per_class_iou[1:])
    mean_class_acc = np.mean(
        (np.array(total_correct_class) / (np.array(total_seen_class, dtype=float) + 1e-6))[1:])
    point_acc = total_correct / float(total_seen)

    iou_per_class_str = '------- IoU --------\n'
    for l in range(NUM_CLASSES):
        iou_per_class_str += 'class %s weight: %.3f, IoU: %.3f \n' % (
            seg_label_to_cat[l] + ' ' * (14 - len(seg_label_to_cat[l])), labelweights[l],
            total_correct_class[l] / float(total_iou_deno_class[l] + 1e-6))

    print(iou_per_class_str)
    print('eval point avg class IoU: %f' % mIoU)
    print('eval point accuracy: %f' % point_acc)
    print('eval point avg class acc: %f' % mean_class_acc)


if __name__ == "__main__":
    main()
