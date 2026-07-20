"""Voxelized SemanticKITTI dataset for sparse-conv training.

Reuses the exact on-disk layout your PointNet++ project already uses:
    data_root/sequences/{seq}/velodyne/*.bin
    data_root/labels/{seq}/labels/*.label
    data_root/semantic-kitti.yaml

Unlike the PointNet++ loader (which samples a fixed 4096 points and
normalizes to a unit sphere), this loader keeps the FULL scan and
voxelizes it on a metric grid (default 5cm cells). This is the key
conceptual difference: instead of throwing away points via FPS sampling,
sparse-conv keeps everything and only merges points that land in the
same voxel. Small objects (poles, pedestrians) survive because they
just aren't downsampled away.
"""

import os
import numpy as np
import yaml
import torch
from torch.utils.data import Dataset

NUM_CLASSES = 20  # matches your existing SemanticKITTIDataLoader (0..19)


class VoxelizedSemanticKITTI(Dataset):
    def __init__(self, split="train", data_root="D:/dataset/", voxel_size=0.05,
                 max_points_per_voxel=None, max_scans=None):
        """
        split: 'train' or 'valid' (matches keys in semantic-kitti.yaml -> split)
        voxel_size: edge length of a cubic voxel, in meters
        """
        self.data_root = data_root
        self.voxel_size = voxel_size

        config_path = os.path.join(data_root, "semantic-kitti.yaml")
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        self.learning_map = config["learning_map"]
        self._build_remap_lut()

        sequences = [str(s).zfill(2) for s in config["split"][split]]

        self.scan_files = []
        self.label_files = []
        for seq in sequences:
            velodyne_dir = os.path.join(data_root, "sequences", seq, "velodyne")
            label_dir = os.path.join(data_root, "labels", seq, "labels")
            scan_files = sorted(f for f in os.listdir(velodyne_dir) if f.endswith(".bin"))
            for scan_file in scan_files:
                self.scan_files.append(os.path.join(velodyne_dir, scan_file))
                self.label_files.append(
                    os.path.join(label_dir, scan_file.replace(".bin", ".label"))
                )

        if max_scans is not None:
            self.scan_files = self.scan_files[:max_scans]
            self.label_files = self.label_files[:max_scans]

        print(f"[VoxelizedSemanticKITTI] {split}: {len(self.scan_files)} scans, "
              f"voxel_size={voxel_size}m")

    def _build_remap_lut(self):
        max_key = max(self.learning_map.keys())
        lut = np.zeros((max_key + 1,), dtype=np.int64)
        for k, v in self.learning_map.items():
            lut[k] = v
        self.remap_lut = lut

    def __len__(self):
        return len(self.scan_files)

    def __getitem__(self, idx):
        scan = np.fromfile(self.scan_files[idx], dtype=np.float32).reshape(-1, 4)
        xyz = scan[:, :3]
        intensity = scan[:, 3:4]

        raw_labels = np.fromfile(self.label_files[idx], dtype=np.uint32)
        raw_labels = raw_labels & 0xFFFF
        labels = self.remap_lut[raw_labels].astype(np.int64)

        # --- voxelization ---
        # Map each point to an integer voxel coordinate. Points sharing a
        # coordinate get merged into one sparse-tensor entry.
        coords = np.floor(xyz / self.voxel_size).astype(np.int64)
        # Shift to non-negative (spconv requires coords >= 0)
        coords -= coords.min(axis=0, keepdims=True)

        # Deduplicate voxels: keep first point's intensity/xyz, majority label.
        # (A simple, fast approach -- good enough for a first sparse-conv pass;
        # more sophisticated voxel feature encoders average features instead.)
        _, unique_idx, inverse = np.unique(
            coords, axis=0, return_index=True, return_inverse=True
        )
        voxel_coords = coords[unique_idx]                     # (V, 3)
        voxel_feat = intensity[unique_idx]                     # (V, 1)

        # Majority label per voxel, vectorized: pack (voxel, label) into a
        # single key, bincount once, reshape to (V, NUM_CLASSES), argmax per
        # row. Equivalent to the old per-voxel Python loop but O(N) instead
        # of O(V*N) -- the loop took ~3s/scan (~16h/epoch on this dataset).
        num_voxels = len(unique_idx)
        keys = inverse * NUM_CLASSES + labels
        counts = np.bincount(keys, minlength=num_voxels * NUM_CLASSES)
        voxel_labels = counts.reshape(num_voxels, NUM_CLASSES).argmax(axis=1)

        return {
            "coords": torch.from_numpy(voxel_coords).int(),   # (V,3) int voxel idx
            "feats": torch.from_numpy(voxel_feat).float(),     # (V,1) intensity
            "labels": torch.from_numpy(voxel_labels).long(),   # (V,)
        }


def sparse_collate(batch):
    """Collate a list of samples into a batched sparse-tensor input for spconv.

    spconv expects coords as (N_total, 4): [batch_idx, x, y, z].
    """
    coords_list, feats_list, labels_list = [], [], []
    for b, sample in enumerate(batch):
        c = sample["coords"]
        batch_col = torch.full((c.shape[0], 1), b, dtype=torch.int32)
        coords_list.append(torch.cat([batch_col, c], dim=1))
        feats_list.append(sample["feats"])
        labels_list.append(sample["labels"])

    coords = torch.cat(coords_list, dim=0)
    feats = torch.cat(feats_list, dim=0)
    labels = torch.cat(labels_list, dim=0)
    return {"coords": coords, "feats": feats, "labels": labels}
