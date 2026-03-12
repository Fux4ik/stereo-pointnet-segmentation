# raft_stereo_realtime.py
import sys
sys.path.append('RAFT-Stereo/core')
sys.path.append('RAFT-Stereo')

import numpy as np
import cv2
import torch
import argparse
from raft_stereo import RAFTStereo
from utils.utils import InputPadder

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {DEVICE}")

# ── Model configs ─────────────────────────────────────────────
MODEL_CONFIGS = {
    'realtime':   dict(n_downsample=3, n_gru_layers=2, shared_backbone=True),
    'eth3d':      dict(n_downsample=2, n_gru_layers=3, shared_backbone=False),
    'sceneflow':  dict(n_downsample=2, n_gru_layers=3, shared_backbone=False),
    'middlebury': dict(n_downsample=2, n_gru_layers=3, shared_backbone=False),
    'iraft':      dict(n_downsample=2, n_gru_layers=3, shared_backbone=False),
}

MODEL_FILES = {
    'realtime':   'my_stereo_finetuned.pth',#'RAFT-Stereo/raftstereo-realtime.pth',
    'eth3d':      'RAFT-Stereo/raftstereo-eth3d.pth',
    'sceneflow':  'RAFT-Stereo/raftstereo-sceneflow.pth',
    'middlebury': 'RAFT-Stereo/raftstereo-middlebury.pth',
    'iraft':      'RAFT-Stereo/iraftstereo_rvc.pth',
}

# ── Parse args ────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--model', default='realtime',
                    choices=list(MODEL_CONFIGS.keys()),
                    help='Model to use: realtime, eth3d, sceneflow, middlebury, iraft')
parser.add_argument('--valid_iters', type=int, default=7)
parser.add_argument('--mixed_precision', action='store_true', default=True)
parser.add_argument('--hidden_dims', nargs='+', type=int, default=[128]*3)
parser.add_argument('--corr_implementation', default='reg')
parser.add_argument('--corr_levels', type=int, default=4)
parser.add_argument('--corr_radius', type=int, default=4)
parser.add_argument('--context_norm', default='batch')
parser.add_argument('--slow_fast_gru', action='store_true', default=False)
args = parser.parse_args()

# Apply model-specific config
cfg = MODEL_CONFIGS[args.model]
args.n_downsample    = cfg['n_downsample']
args.n_gru_layers    = cfg['n_gru_layers']
args.shared_backbone = cfg['shared_backbone']
args.restore_ckpt    = MODEL_FILES[args.model]

print(f"Model: {args.model} | File: {args.restore_ckpt}")
print(f"Config: n_downsample={args.n_downsample}, n_gru_layers={args.n_gru_layers}, shared_backbone={args.shared_backbone}")

# ── Load calibration ──────────────────────────────────────────
calib = np.load('stereo_calibration.npz')
K_left     = calib['K_left']
dist_left  = calib['dist_left']
K_right    = calib['K_right']
dist_right = calib['dist_right']
R          = calib['R']
T          = calib['T']
img_shape  = tuple(calib['img_shape'])

print(f"Calibration loaded | Image shape: {img_shape}")
print(f"Baseline: {np.linalg.norm(T)*1000:.1f} mm")

# ── Rectification maps ────────────────────────────────────────
R_left, R_right, P_left, P_right, Q, _, _ = cv2.stereoRectify(
    K_left, dist_left, K_right, dist_right,
    img_shape, R, T, alpha=0)

map_left_x,  map_left_y  = cv2.initUndistortRectifyMap(
    K_left,  dist_left,  R_left,  P_left,  img_shape, cv2.CV_32FC1)
map_right_x, map_right_y = cv2.initUndistortRectifyMap(
    K_right, dist_right, R_right, P_right, img_shape, cv2.CV_32FC1)

# ── Load RAFT-Stereo model ────────────────────────────────────
model = torch.nn.DataParallel(RAFTStereo(args), device_ids=[0])
state_dict = torch.load(args.restore_ckpt, map_location=DEVICE, weights_only=False)
#model.load_state_dict(torch.load(args.restore_ckpt, map_location=DEVICE))
model = model.module
model.to(DEVICE)
model.eval()
print("✓ RAFT-Stereo loaded!")

# ── Open cameras ──────────────────────────────────────────────
cap_left  = cv2.VideoCapture(0)
cap_right = cv2.VideoCapture(1)

if not cap_left.isOpened():
    print("❌ Cannot open left camera (index 0)")
    exit()
if not cap_right.isOpened():
    print("❌ Cannot open right camera (index 1)")
    exit()

cap_left.set(cv2.CAP_PROP_FRAME_WIDTH,  img_shape[0])
cap_left.set(cv2.CAP_PROP_FRAME_HEIGHT, img_shape[1])
cap_right.set(cv2.CAP_PROP_FRAME_WIDTH,  img_shape[0])
cap_right.set(cv2.CAP_PROP_FRAME_HEIGHT, img_shape[1])

print("✓ Cameras opened!")
print("Controls: 's' = save point cloud | 'q' = quit")

save_count   = 0
baseline     = np.linalg.norm(T)
focal_length = P_left[0, 0]

def frame_to_tensor(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float()
    return tensor[None].to(DEVICE)

while True:
    ret_left,  frame_left  = cap_left.read()
    ret_right, frame_right = cap_right.read()

    if not ret_left or not ret_right:
        print("❌ Camera read error")
        break

    rect_left  = cv2.remap(frame_left,  map_left_x,  map_left_y,  cv2.INTER_LINEAR)
    rect_right = cv2.remap(frame_right, map_right_x, map_right_y, cv2.INTER_LINEAR)

    with torch.no_grad():
        img1 = frame_to_tensor(rect_left)
        img2 = frame_to_tensor(rect_right)
        padder = InputPadder(img1.shape, divis_by=32)
        img1, img2 = padder.pad(img1, img2)
        _, disparity = model(img1, img2, iters=args.valid_iters, test_mode=True)
        disparity = padder.unpad(disparity).squeeze().cpu().numpy()

    disparity = disparity
    depth = np.zeros_like(disparity)
    valid = disparity > 0.5
    depth[valid] = (baseline * focal_length) / disparity[valid]

    disp_vis   = cv2.normalize(disparity, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    disp_color = cv2.applyColorMap(disp_vis, cv2.COLORMAP_JET)

    valid_depth = depth[(depth > 0.1) & (depth < 10.0)]
    if len(valid_depth) > 0:
        avg_depth = valid_depth.mean()
        cv2.putText(disp_color, f"Avg depth: {avg_depth:.2f}m",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
    else:
        cv2.putText(disp_color, "No valid depth",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

    cv2.putText(disp_color, f"Model: {args.model} | 's'=save 'q'=quit",
                (10, disp_color.shape[0]-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

    cv2.imshow('Left Camera',  rect_left)
    cv2.imshow('Right Camera', rect_right)
    cv2.imshow('Depth Map (RAFT-Stereo)', disp_color)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('s'):
        points_3D = cv2.reprojectImageTo3D(disparity, Q)
        colors    = cv2.cvtColor(rect_left, cv2.COLOR_BGR2RGB)
        mask      = valid & (depth > 0.1) & (depth < 8.0)
        points    = points_3D[mask]
        cols      = colors[mask]
        save_count += 1
        filename = f'point_cloud_{save_count:03d}.npz'
        np.savez(filename, points=points, colors=cols)
        print(f"✓ Saved {filename} — {len(points):,} points")

    elif key == ord('q'):
        break

cap_left.release()
cap_right.release()
cv2.destroyAllWindows()
print("Done!")