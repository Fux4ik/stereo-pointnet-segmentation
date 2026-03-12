# pointnet_inference.py
# Runs PointNet++ semantic segmentation on a stereo point cloud
# Usage: python pointnet_inference.py --input point_cloud_001.npz

import sys
import argparse
import numpy as np
import torch
import open3d as o3d

sys.path.append('models')
from pointnet2_sem_seg_msg import get_model

# S3DIS class names and colors
CLASS_NAMES = [
    'ceiling', 'floor', 'wall', 'beam', 'column',
    'window', 'door', 'table', 'chair', 'sofa',
    'bookcase', 'board', 'clutter'
]

CLASS_COLORS = np.array([
    [0,   255, 0  ],  # ceiling   - green
    [0,   0,   255],  # floor     - blue
    [255, 255, 0  ],  # wall      - yellow
    [135, 206, 235],  # beam      - sky blue
    [255, 165, 0  ],  # column    - orange
    [128, 0,   128],  # window    - purple
    [255, 0,   255],  # door      - magenta
    [139, 69,  19 ],  # table     - brown
    [255, 0,   0  ],  # chair     - red
    [0,   128, 128],  # sofa      - teal
    [255, 20,  147],  # bookcase  - pink
    [64,  64,  64 ],  # board     - dark gray
    [192, 192, 192],  # clutter   - light gray
], dtype=np.float64) / 255.0

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {DEVICE}")


def load_model(checkpoint_path):
    model = get_model(13).to(DEVICE)
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"✓ Model loaded from {checkpoint_path}")
    return model


def preprocess_block(points, colors, center, block_size=1.0, num_points=4096):
    """Extract a block of points around center and prepare for model input."""
    # Filter points within block
    mask = (
        (points[:, 0] >= center[0] - block_size / 2) &
        (points[:, 0] <= center[0] + block_size / 2) &
        (points[:, 1] >= center[1] - block_size / 2) &
        (points[:, 1] <= center[1] + block_size / 2)
    )
    block_points = points[mask]
    block_colors = colors[mask]

    if len(block_points) < 100:
        return None, None

    # Sample or pad to num_points
    if len(block_points) >= num_points:
        idx = np.random.choice(len(block_points), num_points, replace=False)
    else:
        idx = np.random.choice(len(block_points), num_points, replace=True)

    block_points = block_points[idx]
    block_colors = block_colors[idx]

    # Normalize xyz within block
    xyz = block_points.copy()
    xyz[:, 0] -= xyz[:, 0].min()
    xyz[:, 1] -= xyz[:, 1].min()
    xyz[:, 2] -= xyz[:, 2].min()
    max_val = xyz.max() + 1e-6
    xyz_norm = xyz / max_val  # normalized xyz

    rgb_norm = block_colors.astype(np.float32) / 255.0

    # Input: [xyz, rgb, xyz_normalized] = 9 features
    features = np.concatenate([block_points, rgb_norm, xyz_norm], axis=1)  # (N, 9)
    return features, mask, idx


def run_inference(model, points, colors, block_size=1.5, stride=0.75, num_points=4096):
    """Sliding window inference over the full point cloud."""
    print(f"Running inference on {len(points):,} points...")

    # Initialize vote arrays
    votes = np.zeros((len(points), 13), dtype=np.float32)
    vote_counts = np.zeros(len(points), dtype=np.int32)

    # Sliding window grid
    x_min, x_max = points[:, 0].min(), points[:, 0].max()
    y_min, y_max = points[:, 1].min(), points[:, 1].max()

    x_centers = np.arange(x_min + block_size/2, x_max, stride)
    y_centers = np.arange(y_min + block_size/2, y_max, stride)

    total_blocks = len(x_centers) * len(y_centers)
    processed = 0

    for cx in x_centers:
        for cy in y_centers:
            # Get block mask
            mask = (
                (points[:, 0] >= cx - block_size/2) &
                (points[:, 0] <= cx + block_size/2) &
                (points[:, 1] >= cy - block_size/2) &
                (points[:, 1] <= cy + block_size/2)
            )
            block_points = points[mask]
            block_colors = colors[mask]

            if len(block_points) < 100:
                processed += 1
                continue

            # Sample to num_points
            if len(block_points) >= num_points:
                idx = np.random.choice(len(block_points), num_points, replace=False)
            else:
                idx = np.random.choice(len(block_points), num_points, replace=True)

            sampled_points = block_points[idx]
            sampled_colors = block_colors[idx]

            # Normalize
            xyz = sampled_points.copy()
            xyz_norm = xyz - xyz.min(axis=0)
            xyz_norm = xyz_norm / (xyz_norm.max() + 1e-6)
            rgb_norm = sampled_colors.astype(np.float32) / 255.0

            # Build input tensor (B, 9, N)
            features = np.concatenate([sampled_points, rgb_norm, xyz_norm], axis=1)
            tensor = torch.from_numpy(features).float().unsqueeze(0).transpose(2, 1).to(DEVICE)

            with torch.no_grad():
                pred, _ = model(tensor)
                pred = pred.squeeze(0).cpu().numpy()  # (N, 13)

            # Map back to original indices
            original_indices = np.where(mask)[0][idx]
            for i, orig_idx in enumerate(original_indices):
                votes[orig_idx] += pred[i]
                vote_counts[orig_idx] += 1

            processed += 1
            if processed % 10 == 0:
                print(f"  Blocks: {processed}/{total_blocks}")

    # Final prediction
    labels = np.argmax(votes, axis=1)
    # Points with no votes get 'clutter' label
    labels[vote_counts == 0] = 12

    return labels


def visualize(points, colors, labels):
    """Visualize point cloud with semantic colors using Open3D."""
    print("\nVisualizing results...")
    print("Class distribution:")
    for i, name in enumerate(CLASS_NAMES):
        count = (labels == i).sum()
        if count > 0:
            print(f"  {name:12s}: {count:6,} points ({100*count/len(labels):.1f}%)")

    # Original color cloud
    pcd_original = o3d.geometry.PointCloud()
    pcd_original.points = o3d.utility.Vector3dVector(points)
    pcd_original.colors = o3d.utility.Vector3dVector(colors.astype(np.float64) / 255.0)

    # Semantic color cloud
    sem_colors = CLASS_COLORS[labels]
    pcd_semantic = o3d.geometry.PointCloud()
    pcd_semantic.points = o3d.utility.Vector3dVector(points)
    pcd_semantic.colors = o3d.utility.Vector3dVector(sem_colors)

    # Shift semantic cloud to the right for side-by-side view
    offset = np.array([points[:, 0].max() - points[:, 0].min() + 0.5, 0, 0])
    pcd_semantic.translate(offset)

    print("\nShowing: LEFT = original RGB | RIGHT = semantic segmentation")
    print("Controls: drag to rotate, scroll to zoom, 'q' to quit")
    o3d.visualization.draw_geometries(
        [pcd_original, pcd_semantic],
        window_name='PointNet++ Semantic Segmentation',
        width=1400, height=700
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='point_cloud_001.npz', help='Input .npz point cloud')
    parser.add_argument('--checkpoint', default='log/sem_seg/pointnet2_msg/checkpoints/best_model.pth',
                        help='Path to trained model checkpoint')
    parser.add_argument('--block_size', type=float, default=1.5, help='Block size for sliding window (meters)')
    parser.add_argument('--stride', type=float, default=0.75, help='Stride for sliding window (meters)')
    parser.add_argument('--num_points', type=int, default=4096, help='Points per block')
    args = parser.parse_args()

    # Load point cloud
    print(f"Loading point cloud: {args.input}")
    data = np.load(args.input)
    points = data['points'].astype(np.float32)
    colors = data['colors'].astype(np.float32)
    print(f"  {len(points):,} points loaded")
    print(f"  X: {points[:,0].min():.2f} to {points[:,0].max():.2f}")
    print(f"  Y: {points[:,1].min():.2f} to {points[:,1].max():.2f}")
    print(f"  Z: {points[:,2].min():.2f} to {points[:,2].max():.2f}")

    # Load model
    model = load_model(args.checkpoint)

    # Run inference
    labels = run_inference(model, points, colors,
                           block_size=args.block_size,
                           stride=args.stride,
                           num_points=args.num_points)

    # Save results
    output_file = args.input.replace('.npz', '_segmented.npz')
    np.savez(output_file, points=points, colors=colors, labels=labels)
    print(f"\n✓ Saved segmented cloud to: {output_file}")

    # Visualize
    visualize(points, colors, labels)


if __name__ == '__main__':
    main()