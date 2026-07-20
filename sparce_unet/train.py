"""Train the sparse-conv U-Net on SemanticKITTI, for direct comparison against
train_semseg.py (PointNet++) in this same repo.

Lives at: <repo_root>/sparse_unet/train.py
Reuses the exact same data on disk that train_semseg.py already uses --
no separate download, no path changes needed.

Usage (run from the sparse_unet/ folder):
    python train.py --epoch 50 --voxel_size 0.05 --log_dir reproduce_run

Checkpoints land in log/sparse_unet/<log_dir>/checkpoints/best_model.pth,
mirroring the log/sem_seg/<log_dir>/ layout train_semseg.py already uses,
so both runs are easy to find side by side.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data_utils.voxel_dataset import VoxelizedSemanticKITTI, sparse_collate, NUM_CLASSES
from models.sparse_unet import SparseUNet

# Same dataset root your SemanticKITTIDataLoader.py already points at.
# Change this here if your PointNet++ training script uses a different path.
DATA_ROOT = "D:/dataset/"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, default=DATA_ROOT)
    p.add_argument("--voxel_size", type=float, default=0.05)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--epoch", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--base_channels", type=int, default=32)
    p.add_argument("--log_dir", type=str, default="sparse_unet_run")
    p.add_argument("--num_workers", type=int, default=0)  # 0 is safest on Windows
    p.add_argument("--max_scans", type=int, default=None,
                    help="cap scans per split (train/valid each), for quick smoke tests")
    return p.parse_args()


def compute_iou(conf_matrix, ignore_index=0):
    """conf_matrix: (C,C) numpy, rows=target, cols=pred. Returns (miou, per_class)."""
    ious = {}
    valid = []
    for c in range(conf_matrix.shape[0]):
        if c == ignore_index:
            continue
        tp = conf_matrix[c, c]
        fp = conf_matrix[:, c].sum() - tp
        fn = conf_matrix[c, :].sum() - tp
        denom = tp + fp + fn
        iou = tp / denom if denom > 0 else float("nan")
        ious[c] = iou
        if not np.isnan(iou):
            valid.append(iou)
    miou = float(np.mean(valid)) if valid else float("nan")
    return miou, ious


def run_epoch(model, loader, criterion, device, optimizer=None):
    train = optimizer is not None
    model.train() if train else model.eval()

    total_loss, n_batches = 0.0, 0
    conf = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

    for batch in loader:
        coords = batch["coords"].to(device)
        feats = batch["feats"].to(device)
        labels = batch["labels"].to(device)
        batch_size = int(coords[:, 0].max().item()) + 1

        with torch.set_grad_enabled(train):
            logits = model(coords, feats, batch_size)  # (N, num_classes)
            loss = criterion(logits, labels)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        total_loss += loss.item()
        n_batches += 1

        pred = logits.argmax(dim=1).detach().cpu().numpy()
        target = labels.cpu().numpy()
        idx = target * NUM_CLASSES + pred
        conf += np.bincount(idx, minlength=NUM_CLASSES * NUM_CLASSES).reshape(
            NUM_CLASSES, NUM_CLASSES
        )

    miou, ious = compute_iou(conf)
    return total_loss / max(n_batches, 1), miou, ious


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} | voxel_size: {args.voxel_size}m | data_root: {args.data_root}")

    train_ds = VoxelizedSemanticKITTI("train", args.data_root, args.voxel_size,
                                      max_scans=args.max_scans)
    val_ds = VoxelizedSemanticKITTI("valid", args.data_root, args.voxel_size,
                                    max_scans=args.max_scans)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, collate_fn=sparse_collate,
                              drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, collate_fn=sparse_collate)

    model = SparseUNet(in_channels=1, num_classes=NUM_CLASSES,
                       base_channels=args.base_channels).to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.7)

    # log/sparse_unet/<log_dir>/checkpoints/ -- mirrors log/sem_seg/<log_dir>/ from train_semseg.py
    ckpt_dir = Path("log") / "sparse_unet" / args.log_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_miou = 0.0
    for epoch in range(1, args.epoch + 1):
        t0 = time.time()
        tr_loss, tr_miou, _ = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_miou, val_ious = run_epoch(model, val_loader, criterion, device)
        scheduler.step()
        dt = time.time() - t0

        print(f"[{epoch:03d}/{args.epoch}] ({dt:.0f}s) "
              f"train loss {tr_loss:.3f} mIoU {tr_miou:.3f} | "
              f"val loss {val_loss:.3f} mIoU {val_miou:.3f}")

        if val_miou > best_miou:
            best_miou = val_miou
            torch.save({"model": model.state_dict(),
                        "miou": val_miou,
                        "args": vars(args)},
                       ckpt_dir / "best_model.pth")
            print(f"    saved best_model.pth (mIoU {val_miou:.3f})")

    print(f"Done. Best val mIoU: {best_miou:.3f}")


if __name__ == "__main__":
    main()
