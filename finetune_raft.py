# finetune_raft.py
# Дообучает RAFT-Stereo на твоих данных из dataset/left и dataset/right
# Pseudo-GT генерируется через SGBM

import sys
sys.path.append('RAFT-Stereo/core')
sys.path.append('RAFT-Stereo')

import os
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from raft_stereo import RAFTStereo
from utils.utils import InputPadder
import argparse

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {DEVICE}")

# ── Аргументы (совместимы с raft_stereo_realtime.py) ──────────
parser = argparse.ArgumentParser()
parser.add_argument('--model', default='realtime',
                    choices=['realtime', 'eth3d', 'sceneflow', 'middlebury', 'iraft'])
parser.add_argument('--valid_iters',        type=int,   default=7)
parser.add_argument('--mixed_precision',    action='store_true', default=True)
parser.add_argument('--hidden_dims',        nargs='+',  type=int, default=[128]*3)
parser.add_argument('--corr_implementation', default='reg')
parser.add_argument('--corr_levels',        type=int,   default=4)
parser.add_argument('--corr_radius',        type=int,   default=4)
parser.add_argument('--context_norm',       default='batch')
parser.add_argument('--slow_fast_gru',      action='store_true', default=False)
# Fine-tune параметры
parser.add_argument('--epochs',     type=int,   default=20)
parser.add_argument('--batch_size', type=int,   default=2)
parser.add_argument('--lr',         type=float, default=1e-4)
parser.add_argument('--train_iters',type=int,   default=7)
parser.add_argument('--output',     default='my_stereo_finetuned.pth')
args = parser.parse_args()

MODEL_CONFIGS = {
    'realtime':   dict(n_downsample=3, n_gru_layers=2, shared_backbone=True),
    'eth3d':      dict(n_downsample=2, n_gru_layers=3, shared_backbone=False),
    'sceneflow':  dict(n_downsample=2, n_gru_layers=3, shared_backbone=False),
    'middlebury': dict(n_downsample=2, n_gru_layers=3, shared_backbone=False),
    'iraft':      dict(n_downsample=2, n_gru_layers=3, shared_backbone=False),
}
MODEL_FILES = {
    'realtime':   'RAFT-Stereo/raftstereo-realtime.pth',
    'eth3d':      'RAFT-Stereo/raftstereo-eth3d.pth',
    'sceneflow':  'RAFT-Stereo/raftstereo-sceneflow.pth',
    'middlebury': 'RAFT-Stereo/raftstereo-middlebury.pth',
    'iraft':      'RAFT-Stereo/iraftstereo_rvc.pth',
}

cfg = MODEL_CONFIGS[args.model]
args.n_downsample    = cfg['n_downsample']
args.n_gru_layers    = cfg['n_gru_layers']
args.shared_backbone = cfg['shared_backbone']
args.restore_ckpt    = MODEL_FILES[args.model]


# ══════════════════════════════════════════════════════════════
# 1. SGBM — генерация pseudo-GT disparity
# ══════════════════════════════════════════════════════════════
def compute_sgbm_disparity(left_gray, right_gray):
    sgbm = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=128,       # исправлено с 5 на 128
        blockSize=7,
        P1=8  * 3 * 7**2,
        P2=32 * 3 * 7**2,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=32,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
    )
    disp = sgbm.compute(left_gray, right_gray).astype(np.float32) / 16.0
    # Маска невалидных пикселей
    disp[disp <= 0] = 0
    return disp


# ══════════════════════════════════════════════════════════════
# 2. Dataset
# ══════════════════════════════════════════════════════════════
class StereoDataset(Dataset):
    def __init__(self, left_dir, right_dir):
        self.left_files  = sorted(os.listdir(left_dir))
        self.right_files = sorted(os.listdir(right_dir))
        assert len(self.left_files) == len(self.right_files), \
            "Количество левых и правых кадров не совпадает!"
        self.left_dir  = left_dir
        self.right_dir = right_dir
        print(f"Dataset: {len(self.left_files)} pairs found")

    def __len__(self):
        return len(self.left_files)

    def __getitem__(self, idx):
        img_l = cv2.imread(os.path.join(self.left_dir,  self.left_files[idx]))
        img_r = cv2.imread(os.path.join(self.right_dir, self.right_files[idx]))

        gray_l = cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)

        # Pseudo-GT через SGBM
        disp_gt = compute_sgbm_disparity(gray_l, gray_r)

        # BGR → RGB, HWC → CHW, float
        img_l = torch.from_numpy(
            cv2.cvtColor(img_l, cv2.COLOR_BGR2RGB)
        ).permute(2, 0, 1).float()

        img_r = torch.from_numpy(
            cv2.cvtColor(img_r, cv2.COLOR_BGR2RGB)
        ).permute(2, 0, 1).float()

        disp_gt = torch.from_numpy(disp_gt).float()

        return img_l, img_r, disp_gt


# ══════════════════════════════════════════════════════════════
# 3. Loss — только там где SGBM дал валидный ответ
# ══════════════════════════════════════════════════════════════
def sequence_loss(flow_preds, flow_gt, gamma=0.9):
    """
    flow_preds — список промежуточных предсказаний RAFT
    flow_gt    — SGBM disparity (pseudo-GT)
    Считаем loss только на валидных пикселях (disp_gt > 0)
    """
    valid = (flow_gt > 0).unsqueeze(1)  # маска валидных точек
    total_loss = 0.0
    n_preds = len(flow_preds)

    for i, pred in enumerate(flow_preds):
        # Вес: последние предсказания важнее
        weight = gamma ** (n_preds - 1 - i)
        # pred shape: [B, 1, H, W] — берём только диспарити
        diff = torch.abs(pred[:, :1] - flow_gt.unsqueeze(1))
        loss = (diff * valid).mean()
        total_loss += weight * loss

    return total_loss


# ══════════════════════════════════════════════════════════════
# 4. Загрузка модели
# ══════════════════════════════════════════════════════════════
print(f"\nLoading base model: {args.restore_ckpt}")
model = torch.nn.DataParallel(RAFTStereo(args), device_ids=[0])
model.load_state_dict(torch.load(args.restore_ckpt, map_location=DEVICE))
model = model.module
model.to(DEVICE)
model.train()
print("✓ Model loaded!")

# Замораживаем feature extractor — обучаем только GRU и context
# Это важно при малом датасете (< 1000 пар) чтобы не переобучиться
for name, param in model.named_parameters():
    if 'fnet' in name:   # feature network — замораживаем
        param.requires_grad = False
    # cnet (context) и update_block (GRU) — обучаем

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total     = sum(p.numel() for p in model.parameters())
print(f"Trainable params: {trainable:,} / {total:,}")


# ══════════════════════════════════════════════════════════════
# 5. Обучение
# ══════════════════════════════════════════════════════════════
dataset    = StereoDataset('dataset/left', 'dataset/right')
dataloader = DataLoader(dataset, batch_size=args.batch_size,
                        shuffle=True, num_workers=0, drop_last=True)

optimizer = optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=args.lr, weight_decay=1e-5
)
scheduler = optim.lr_scheduler.OneCycleLR(
    optimizer,
    max_lr=args.lr,
    steps_per_epoch=len(dataloader),
    epochs=args.epochs
)

best_loss = float('inf')
print(f"\nStarting fine-tune | Epochs: {args.epochs} | Batch: {args.batch_size} | LR: {args.lr}")
print("=" * 60)

for epoch in range(args.epochs):
    epoch_loss = 0.0
    model.train()

    for batch_idx, (img_l, img_r, disp_gt) in enumerate(dataloader):
        img_l   = img_l.to(DEVICE)
        img_r   = img_r.to(DEVICE)
        disp_gt = disp_gt.to(DEVICE)

        optimizer.zero_grad()

        padder = InputPadder(img_l.shape, divis_by=32)
        img_l_pad, img_r_pad = padder.pad(img_l, img_r)

        # RAFT возвращает список промежуточных предсказаний
        flow_preds = model(img_l_pad, img_r_pad,
                           iters=args.train_iters, test_mode=False)

        # Убираем padding из каждого предсказания
        flow_preds = [padder.unpad(p) for p in flow_preds]

        loss = sequence_loss(flow_preds, disp_gt)
        loss.backward()

        # Gradient clipping — важно для стабильности
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        optimizer.step()
        scheduler.step()

        epoch_loss += loss.item()

        if batch_idx % 10 == 0:
            print(f"  Epoch {epoch+1}/{args.epochs} | "
                  f"Batch {batch_idx+1}/{len(dataloader)} | "
                  f"Loss: {loss.item():.4f}")

    avg_loss = epoch_loss / len(dataloader)
    print(f"Epoch {epoch+1}/{args.epochs} | Avg Loss: {avg_loss:.4f}")

    # Сохраняем лучшую модель
    if avg_loss < best_loss:
        best_loss = avg_loss
        torch.save(model.state_dict(), args.output)
        print(f"  ✓ Saved best model → {args.output} (loss={best_loss:.4f})")

print("=" * 60)
print(f"Fine-tune complete! Best loss: {best_loss:.4f}")
print(f"Model saved: {args.output}")
print(f"\nЧтобы использовать в raft_stereo_realtime.py:")
print(f"  Замени в MODEL_FILES: 'realtime': '{args.output}'")