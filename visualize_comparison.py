"""Side-by-side visual comparison of Ground Truth / PointNet++ / Sparse U-Net
predictions on a single SemanticKITTI val scan.

Picks a scan (by default 08/000092, chosen because it has a decent number of
GT points for the rare small-object classes bicycle/person/bicyclist/pole --
the classes PointNet++'s fixed-point-budget FPS/random sampling tends to
lose, and the sparse U-Net's full-voxel-coverage approach tends to keep.
See sparce_unet/README.md for the underlying comparison story.

NOTE on scan choice: SparseUNet was trained with a fixed spatial_shape of
(3000, 3000, 300) voxels (models/sparse_unet.py). Scans with a handful of
deep z outliers (multipath/ghost LIDAR returns well below the road, seen in
some frames) push the voxel z-range past ~300 (up to 400-570 observed) and
badly degrade the model -- predictions collapse to one dominant class (seen:
~90%+ "vegetation"). This isn't a rendering bug, it's a real limitation of
the trained checkpoint. Candidate scans were screened for this (voxel z-max
comfortably under 300) before picking one; if you point --scan at a
different frame, sanity-check its prediction diversity first.

PointNet++ inference mirrors data_utils/SemanticKITTIDataLoader.py exactly
(random sampling to num_point, centering, unit-sphere normalization).
Sparse U-Net inference mirrors sparce_unet/data_utils/voxel_dataset.py
exactly (voxelization, majority-vote-style unique/inverse mapping), then
broadcasts each voxel's predicted class back onto every original point that
fell into that voxel.

Renders three offscreen PNGs with the *same* camera (Open3D's Filament
OffscreenRenderer isn't supported headless on Windows, so this uses the
legacy Visualizer with a hidden window instead) plus one combined collage
labeled "Ground Truth" / "PointNet++" / "Sparse U-Net".

Small-object classes (bicycle, person, bicyclist, pole) are re-drawn as
enlarged solid 3D spheres, so they stay visible at the rendered point size
instead of disappearing into the point cloud -- this uses real depth-tested
3D geometry (not a 2D compositing trick), so occlusion between highlighted
and ordinary points is still correct. (A concentric black outline sphere
was tried too, but a bigger solid sphere centered on the same point fully
occludes a smaller one from every angle, so that idea was dropped -- see
build_scene_geometries.)

Usage:
    python visualize_comparison.py --scan 000092 --seq 08
"""

import argparse
import importlib.util
import os
import sys

import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
SPARSE_DIR = os.path.join(ROOT_DIR, "sparce_unet")
DATA_ROOT = "D:/dataset/"

CLASSES = ['unlabeled', 'car', 'bicycle', 'motorcycle', 'truck', 'other-vehicle',
           'person', 'bicyclist', 'motorcyclist', 'road', 'parking', 'sidewalk',
           'other-ground', 'building', 'fence', 'vegetation', 'trunk', 'terrain',
           'pole', 'traffic-sign']
NUM_CLASSES = 20
TARGET_CLASSES = [2, 6, 7, 18]  # bicycle, person, bicyclist, pole
NUM_POINT = 4096  # matches train_semseg.py's --npoint default


def load_pointnet2_model(device):
    """Loads root-level `models`/`data_utils` under those exact package
    names, extracts what we need, then evicts them from sys.modules so the
    sparse_unet import below (same package names, different files) doesn't
    collide with them.
    """
    sys.path.insert(0, ROOT_DIR)
    from models.pointnet2_sem_seg import get_model as PointNet2Model

    model = PointNet2Model(NUM_CLASSES).to(device)
    ckpt_path = os.path.join(ROOT_DIR, "log/sem_seg/reproduce_run/checkpoints/best_model_SemanticKITTI.pth")
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"[PointNet++] loaded {ckpt_path} (epoch {ckpt['epoch']}, "
          f"val class-avg IoU {ckpt['class_avg_iou']:.4f})")

    for mod_name in list(sys.modules):
        if mod_name == "models" or mod_name.startswith("models."):
            del sys.modules[mod_name]
    sys.path.remove(ROOT_DIR)
    return model


def load_sparse_unet_model(device):
    sys.path.insert(0, SPARSE_DIR)
    from models.sparse_unet import SparseUNet

    ckpt_path = os.path.join(SPARSE_DIR, "log/sparse_unet/reproduce_run/checkpoints/best_model.pth")
    ckpt = torch.load(ckpt_path, map_location=device)
    base_channels = ckpt["args"]["base_channels"]
    voxel_size = ckpt["args"]["voxel_size"]
    model = SparseUNet(in_channels=1, num_classes=NUM_CLASSES, base_channels=base_channels).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"[SparseUNet] loaded {ckpt_path} (val mIoU {ckpt['miou']:.4f}, "
          f"voxel_size {voxel_size}m)")

    for mod_name in list(sys.modules):
        if mod_name == "models" or mod_name.startswith("models."):
            del sys.modules[mod_name]
    sys.path.remove(SPARSE_DIR)
    return model, voxel_size


def build_remap_lut(data_root):
    cfg = yaml.safe_load(open(os.path.join(data_root, "semantic-kitti.yaml")))
    learning_map = cfg["learning_map"]
    max_key = max(learning_map.keys())
    lut = np.zeros((max_key + 1,), dtype=np.int64)
    for k, v in learning_map.items():
        lut[k] = v
    return lut, cfg


def build_palette(cfg):
    """semantic-kitti.yaml's color_map is BGR (per its own comment); reverse
    to RGB. learning_map_inv maps each of our 20 learning labels back to a
    representative raw label to look the color up.
    """
    color_map = cfg["color_map"]
    inv = cfg["learning_map_inv"]
    palette = np.zeros((NUM_CLASSES, 3), dtype=np.float64)
    for l in range(NUM_CLASSES):
        raw = inv[l]
        bgr = color_map[raw]
        palette[l] = np.array(bgr[::-1], dtype=np.float64) / 255.0
    return palette


def load_scan(data_root, seq, scan_id, lut):
    velodyne_path = os.path.join(data_root, "sequences", seq, "velodyne", f"{scan_id}.bin")
    label_path = os.path.join(data_root, "labels", seq, "labels", f"{scan_id}.label")
    scan = np.fromfile(velodyne_path, dtype=np.float32).reshape(-1, 4)
    xyz = scan[:, :3].astype(np.float64)
    intensity = scan[:, 3:4].astype(np.float32)
    raw_labels = np.fromfile(label_path, dtype=np.uint32) & 0xFFFF
    labels = lut[raw_labels].astype(np.int64)
    return xyz, intensity, labels


def predict_pointnet2(xyz, labels, model, device, num_point=NUM_POINT, seed=42):
    """Mirrors SemanticKITTIDataset.__getitem__: random sample to a fixed
    point budget, center, normalize to a unit sphere -- then predicts.
    Returns (chosen_xyz, chosen_gt_labels, predicted_labels) for the sampled
    subset only, in the scan's original (unnormalized) coordinate frame.
    """
    n = xyz.shape[0]
    rng = np.random.RandomState(seed)
    if n >= num_point:
        choice = rng.choice(n, num_point, replace=False)
    else:
        choice = rng.choice(n, num_point, replace=True)

    pts = xyz[choice, :].astype(np.float32)
    gt_sub = labels[choice]

    centroid = pts.mean(axis=0)
    pts_norm = pts - centroid
    m = np.max(np.sqrt(np.sum(pts_norm ** 2, axis=1)))
    pts_norm = pts_norm / m

    inp = torch.from_numpy(pts_norm).float().unsqueeze(0).transpose(2, 1).to(device)  # (1,3,N)
    with torch.no_grad():
        pred, _ = model(inp)  # (1,N,20) log-softmax
    pred_label = pred[0].argmax(dim=1).cpu().numpy()
    return pts, gt_sub, pred_label


def predict_sparse_unet(xyz, intensity, model, device, voxel_size):
    """Mirrors VoxelizedSemanticKITTI.__getitem__'s voxelization, then
    broadcasts each voxel's prediction back onto every original point that
    fell into that voxel (via the same `inverse` array the dataset uses to
    build majority-vote GT labels).
    """
    coords = np.floor(xyz / voxel_size).astype(np.int64)
    coords -= coords.min(axis=0, keepdims=True)
    _, unique_idx, inverse = np.unique(coords, axis=0, return_index=True, return_inverse=True)
    voxel_coords = coords[unique_idx]
    voxel_feat = intensity[unique_idx]

    coords_t = torch.from_numpy(voxel_coords).int()
    batch_col = torch.zeros((coords_t.shape[0], 1), dtype=torch.int32)
    coords_t = torch.cat([batch_col, coords_t], dim=1).to(device)
    feats_t = torch.from_numpy(voxel_feat).float().to(device)

    with torch.no_grad():
        logits = model(coords_t, feats_t, batch_size=1)
    voxel_pred = logits.argmax(dim=1).cpu().numpy()
    return voxel_pred[inverse]  # (N,) per-point prediction


# ---------------------------------------------------------------------------
# Open3D geometry / rendering helpers
# ---------------------------------------------------------------------------

def make_sphere_field(centers, colors, radius, resolution=5):
    """Batches many small spheres (one per highlighted point) into a single
    TriangleMesh via vectorized numpy construction -- much faster than
    looping o3d mesh-merge calls for thousands of points.
    """
    import open3d as o3d

    template = o3d.geometry.TriangleMesh.create_sphere(radius=radius, resolution=resolution)
    tv = np.asarray(template.vertices)  # (V,3)
    tf = np.asarray(template.triangles)  # (F,3)
    n, v = centers.shape[0], tv.shape[0]

    all_verts = (tv[None, :, :] + centers[:, None, :]).reshape(-1, 3)
    all_colors = np.repeat(colors, v, axis=0)
    all_tris = (tf[None, :, :] + (np.arange(n) * v)[:, None, None]).reshape(-1, 3)

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(all_verts)
    mesh.triangles = o3d.utility.Vector3iVector(all_tris)
    mesh.vertex_colors = o3d.utility.Vector3dVector(all_colors)
    mesh.compute_vertex_normals()
    return mesh


def build_scene_geometries(xyz, labels, palette, highlight_mask, sphere_radius=0.22):
    """Highlighted points are redrawn as solid colored spheres, much bigger
    than the rendered point size, so bicycle/person/bicyclist/pole don't get
    lost in the point cloud. (A concentric black "outline" sphere was tried
    first, but a bigger solid sphere centered on the same point always fully
    occludes a smaller one from every angle -- a true silhouette outline
    needs backface-culling tricks the legacy Open3D visualizer doesn't
    expose -- so this uses a single enlarged sphere instead.)
    """
    import open3d as o3d

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    pcd.colors = o3d.utility.Vector3dVector(palette[labels])

    geoms = [pcd]
    if highlight_mask.any():
        hl_xyz = xyz[highlight_mask]
        hl_colors = palette[labels[highlight_mask]]
        geoms.append(make_sphere_field(hl_xyz, hl_colors, radius=sphere_radius))
    return geoms


def compute_shared_camera(focus_xyz, width, height, zoom=0.24):
    """Auto-fits a hidden window's default camera to the bounding box of the
    highlighted (small-object-class) points, so all three renders frame the
    same region of interest. Returns pinhole camera parameters to replay on
    the real renders.
    """
    import open3d as o3d

    tmp = o3d.geometry.PointCloud()
    tmp.points = o3d.utility.Vector3dVector(focus_xyz)

    vis = o3d.visualization.Visualizer()
    vis.create_window(visible=False, width=width, height=height)
    vis.add_geometry(tmp)
    vc = vis.get_view_control()
    vc.set_lookat(focus_xyz.mean(axis=0))
    vc.set_front([-0.55, -0.55, 0.55])
    vc.set_up([0.0, 0.0, 1.0])
    vc.set_zoom(zoom)
    params = vc.convert_to_pinhole_camera_parameters()
    vis.destroy_window()
    return params


def render_scene(geoms, camera_params, out_path, width, height, point_size=2.2):
    import open3d as o3d

    vis = o3d.visualization.Visualizer()
    vis.create_window(visible=False, width=width, height=height)
    for g in geoms:
        vis.add_geometry(g)
    opt = vis.get_render_option()
    opt.point_size = point_size
    opt.background_color = np.array([1.0, 1.0, 1.0])
    opt.light_on = True
    vc = vis.get_view_control()
    vc.convert_from_pinhole_camera_parameters(camera_params, allow_arbitrary=True)
    vis.poll_events()
    vis.update_renderer()
    vis.capture_screen_image(out_path, do_render=True)
    vis.destroy_window()


def make_collage(paths_and_titles, out_path, caption_h=50):
    imgs = [Image.open(p) for p, _ in paths_and_titles]
    w, h = imgs[0].size
    collage = Image.new("RGB", (w * len(imgs), h + caption_h), "white")
    draw = ImageDraw.Draw(collage)
    try:
        font = ImageFont.truetype("arial.ttf", 28)
    except IOError:
        font = ImageFont.load_default()

    for i, (img, (_, title)) in enumerate(zip(imgs, paths_and_titles)):
        collage.paste(img, (i * w, caption_h))
        bbox = draw.textbbox((0, 0), title, font=font)
        tw = bbox[2] - bbox[0]
        draw.text((i * w + (w - tw) // 2, caption_h // 2 - 14), title, fill="black", font=font)
    collage.save(out_path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, default=DATA_ROOT)
    p.add_argument("--seq", type=str, default="08")
    p.add_argument("--scan", type=str, default="000092")
    p.add_argument("--width", type=int, default=1300)
    p.add_argument("--height", type=int, default=1000)
    p.add_argument("--out_dir", type=str, default=ROOT_DIR)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    lut, cfg = build_remap_lut(args.data_root)
    palette = build_palette(cfg)

    xyz, intensity, gt_labels = load_scan(args.data_root, args.seq, args.scan, lut)
    print(f"Scan {args.seq}/{args.scan}: {xyz.shape[0]} points")

    pn2_model = load_pointnet2_model(device)
    sunet_model, voxel_size = load_sparse_unet_model(device)

    # --- inference ---
    pn2_xyz, pn2_gt_sub, pn2_pred = predict_pointnet2(xyz, gt_labels, pn2_model, device)
    sunet_pred = predict_sparse_unet(xyz, intensity, sunet_model, device, voxel_size)

    n_target_full = np.isin(gt_labels, TARGET_CLASSES).sum()
    n_target_sampled = np.isin(pn2_gt_sub, TARGET_CLASSES).sum()
    print(f"GT target-class points (bicycle/person/bicyclist/pole): "
          f"{n_target_full} in full scan, {n_target_sampled} survived PointNet++'s "
          f"{NUM_POINT}-point sampling")

    # --- shared camera, fit to the full-resolution GT target-class region ---
    focus_mask = np.isin(gt_labels, TARGET_CLASSES)
    camera = compute_shared_camera(xyz[focus_mask], args.width, args.height)

    # --- build the three scenes ---
    gt_geoms = build_scene_geometries(xyz, gt_labels, palette, focus_mask)

    pn2_highlight = np.isin(pn2_gt_sub, TARGET_CLASSES)
    pn2_geoms = build_scene_geometries(pn2_xyz, pn2_pred, palette, pn2_highlight)

    sunet_highlight = focus_mask  # full resolution, same point set as GT
    sunet_geoms = build_scene_geometries(xyz, sunet_pred, palette, sunet_highlight)

    # --- render ---
    gt_png = os.path.join(args.out_dir, f"comparison_scan_{args.scan}_gt.png")
    pn2_png = os.path.join(args.out_dir, f"comparison_scan_{args.scan}_pointnet2.png")
    sunet_png = os.path.join(args.out_dir, f"comparison_scan_{args.scan}_sparseunet.png")

    render_scene(gt_geoms, camera, gt_png, args.width, args.height)
    print(f"Saved {gt_png}")
    render_scene(pn2_geoms, camera, pn2_png, args.width, args.height)
    print(f"Saved {pn2_png}")
    render_scene(sunet_geoms, camera, sunet_png, args.width, args.height)
    print(f"Saved {sunet_png}")

    collage_path = os.path.join(args.out_dir, f"comparison_scan_{args.scan}.png")
    make_collage(
        [(gt_png, "Ground Truth"), (pn2_png, "PointNet++"), (sunet_png, "Sparse U-Net")],
        collage_path,
    )
    print(f"Saved collage {collage_path}")


if __name__ == "__main__":
    main()
