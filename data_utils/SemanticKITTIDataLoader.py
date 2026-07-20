import os
import numpy as np
import yaml
# from tqdm import tqdm
from torch.utils.data import Dataset


class SemanticKITTIDataset(Dataset):
    def __init__(self, split='train', data_root='D:/dataset/', num_point=4096, transform=None):
        super().__init__()
        self.num_point = num_point
        self.transform = transform
        self.data_root = data_root

        # Load config yaml
        config_path = os.path.join(data_root, 'semantic-kitti.yaml')
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)

        # Get learning map (raw label → learning label)
        self.learning_map = config['learning_map']

        # Get sequences for split
        sequences = [str(s).zfill(2) for s in config['split'][split]]

        # Collect all scan and label file paths
        self.scan_files = []
        self.label_files = []

        for seq in sequences:
            velodyne_dir = os.path.join(data_root, 'sequences', seq, 'velodyne')
            label_dir = os.path.join(data_root, 'labels', seq, 'labels')

            scan_files = sorted([f for f in os.listdir(velodyne_dir) if f.endswith('.bin')])

            for scan_file in scan_files:
                self.scan_files.append(os.path.join(velodyne_dir, scan_file))
                label_file = scan_file.replace('.bin', '.label')
                self.label_files.append(os.path.join(label_dir, label_file))

        print(f"Loaded {len(self.scan_files)} scans for {split}")

        # Calculate class weights
        self.labelweights = self._calculate_weights(config['content'])

    def _calculate_weights(self, content_dict):
        # Use class distribution from yaml to compute weights
        weights = np.zeros(20)
        for label_id in range(20):
            # Find corresponding raw label
            count = 0
            for raw_label, learning_label in self.learning_map.items():
                if learning_label == label_id and raw_label in content_dict:
                    count += content_dict[raw_label]

            if count > 0:
                weights[label_id] = 1.0 / np.log(1.2 + count)
            else:
                weights[label_id] = 0.0

        return weights


    def _remap_labels(self, raw_labels):
        # Remap raw labels to learning labels (0-19)
        learning_labels = np.zeros_like(raw_labels, dtype=np.int32)
        for raw_label, learning_label in self.learning_map.items():
            learning_labels[raw_labels == raw_label] = learning_label
        return learning_labels

    def __getitem__(self, idx):
        # Load point cloud from .bin file (x, y, z, intensity)
        scan = np.fromfile(self.scan_files[idx], dtype=np.float32).reshape(-1, 4)
        points = scan[:, :3]  # Use only x,y,z (ignore intensity)

        # Load semantic labels from .label file
        raw_labels = np.fromfile(self.label_files[idx], dtype=np.uint32)
        raw_labels = raw_labels & 0xFFFF  # Extract semantic label (lower 16 bits)

        # Remap to learning labels (0-19)
        labels = self._remap_labels(raw_labels)

        # Downsample/upsample to fixed number of points
        if len(points) >= self.num_point:
            choice = np.random.choice(len(points), self.num_point, replace=False)
        else:
            choice = np.random.choice(len(points), self.num_point, replace=True)

        points = points[choice, :]
        labels = labels[choice]

        # Center the point cloud (normalization)
        centroid = points.mean(axis=0)
        points = points - centroid
        m = np.max(np.sqrt(np.sum(points ** 2, axis=1)))
        points = points / m

        if self.transform is not None:
            points, labels = self.transform(points, labels)

        return points, labels

    def __len__(self):
        return len(self.scan_files)


if __name__ == '__main__':
    # Test the dataloader
    dataset = SemanticKITTIDataset(split='train', data_root='D:/dataset/', num_point=4096)
    print(f'Dataset size: {len(dataset)}')
    points, labels = dataset[0]
    print(f'Points shape: {points.shape}')
    print(f'Labels shape: {labels.shape}')
    print(f'Unique labels: {np.unique(labels)}')  # Should be 0-19 now!
