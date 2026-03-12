import numpy as np

# Путь к твоим данным
scan_path = 'D:/dataset/sequences/00/velodyne/000000.bin'
label_path = 'D:/dataset/labels/00/labels/000000.label'

scan = np.fromfile(scan_path, dtype=np.float32).reshape(-1, 4)
labels = np.fromfile(label_path, dtype=np.uint32) & 0xFFFF

print(f"✅ Points: {len(scan)}")
print(f"✅ Labels: {len(labels)}")
print(f"✅ Unique classes: {np.unique(labels)[:10]}...")  # первые 10
print(f"✅ First point: {scan[0]}")