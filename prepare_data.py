"""
S3DIS Data Preparation Script
Converts raw .txt files to .npy format for PointNet++ training

Usage:
    python prepare_data.py --data_path /path/to/Stanford3dDataset_v1.2_Aligned_Version
                           --output_path /path/to/output/stanford_indoor3d

Structure expected:
    Stanford3dDataset_v1.2_Aligned_Version/
        Area_1/
            office_1/
                Annotations/
                    chair_1.txt
                    wall_1.txt
                    ...
        Area_2/
        ...
"""

import os
import numpy as np
import argparse
from tqdm import tqdm

# S3DIS class labels
CLASS_NAMES = ['ceiling', 'floor', 'wall', 'beam', 'column',
               'window', 'door', 'table', 'chair', 'sofa',
               'bookcase', 'board', 'clutter']

CLASS2LABEL = {cls: i for i, cls in enumerate(CLASS_NAMES)}


def process_room(room_path, output_path):
    """
    Process one room: read all annotation .txt files,
    combine into single N x 7 array (xyzrgb + label),
    save as .npy file.
    """
    annotations_path = os.path.join(room_path, 'Annotations')
    if not os.path.exists(annotations_path):
        print(f"  [WARNING] No Annotations folder in {room_path}, skipping.")
        return

    points_list = []

    for ann_file in os.listdir(annotations_path):
        if not ann_file.endswith('.txt'):
            continue

        # Get class label from filename (e.g. chair_1.txt -> chair)
        class_name = ann_file.split('_')[0]
        if class_name not in CLASS2LABEL:
            class_name = 'clutter'  # unknown objects -> clutter
        label = CLASS2LABEL[class_name]

        ann_file_path = os.path.join(annotations_path, ann_file)
        try:
            # Each line: x y z r g b
            points = np.loadtxt(ann_file_path)
            if points.ndim == 1:
                points = points.reshape(1, -1)
            if points.shape[1] < 6:
                print(f"  [WARNING] Unexpected format in {ann_file}, skipping.")
                continue

            # Add label column
            labels = np.full((points.shape[0], 1), label, dtype=np.float32)
            points_with_label = np.hstack([points[:, :6], labels])  # N x 7
            points_list.append(points_with_label)

        except Exception as e:
            print(f"  [ERROR] Failed to read {ann_file}: {e}")
            continue

    if not points_list:
        print(f"  [WARNING] No valid annotation files in {room_path}")
        return

    # Combine all objects in the room
    room_data = np.vstack(points_list).astype(np.float32)  # N x 7

    # Save as .npy
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.save(output_path, room_data)


def prepare_s3dis(data_path, output_path):
    """
    Process all areas and rooms in S3DIS dataset.
    """
    os.makedirs(output_path, exist_ok=True)

    areas = sorted([d for d in os.listdir(data_path) if d.startswith('Area_')])
    if not areas:
        print(f"[ERROR] No Area_ folders found in {data_path}")
        return

    print(f"Found {len(areas)} areas: {areas}")
    total_rooms = 0

    for area in areas:
        area_path = os.path.join(data_path, area)
        rooms = sorted([d for d in os.listdir(area_path)
                        if os.path.isdir(os.path.join(area_path, d))])

        print(f"\nProcessing {area} — {len(rooms)} rooms...")

        for room in tqdm(rooms, desc=area):
            room_path = os.path.join(area_path, room)
            output_file = os.path.join(output_path, f"{area}_{room}.npy")

            if os.path.exists(output_file):
                # Skip already processed rooms
                continue

            process_room(room_path, output_file)
            total_rooms += 1

    print(f"\nDone! Processed {total_rooms} rooms.")
    print(f"Output saved to: {output_path}")

    # Quick check
    npy_files = [f for f in os.listdir(output_path) if f.endswith('.npy')]
    print(f"Total .npy files created: {len(npy_files)}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Prepare S3DIS dataset for PointNet++')
    parser.add_argument('--data_path', type=str, required=True,
                        help='Path to Stanford3dDataset_v1.2_Aligned_Version folder')
    parser.add_argument('--output_path', type=str, default='./stanford_indoor3d',
                        help='Output folder for .npy files (default: ./stanford_indoor3d)')
    args = parser.parse_args()

    print(f"Input:  {args.data_path}")
    print(f"Output: {args.output_path}")
    prepare_s3dis(args.data_path, args.output_path)
