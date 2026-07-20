# stereo_calibration.py
import numpy as np
import cv2
import glob

# Checkerboard dimensions (internal corners)
CHECKERBOARD = (9, 6)  # Must match what you used in capture
square_size = 0.025  # 25mm squares - ADJUST THIS to your actual checkerboard size!

# Prepare object points (0,0,0), (1,0,0), (2,0,0) ...
objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
objp *= square_size

# Storage
objpoints = []  # 3D points in real world
imgpoints_left = []  # 2D points in left image
imgpoints_right = []  # 2D points in right image

# Load calibration images
left_images = sorted(glob.glob('calib_images/left*.jpg'))
right_images = sorted(glob.glob('calib_images/right*.jpg'))

print("=" * 60)
print("STEREO CAMERA CALIBRATION")
print("=" * 60)
print(f"Found {len(left_images)} image pairs\n")

if len(left_images) == 0:
    print("ERROR: No images found in 'calib_images/' folder!")
    print("Make sure you ran capture_calibration.py first")
    exit()

# Process each image pair
valid_pairs = 0
for left_img, right_img in zip(left_images, right_images):
    img_left = cv2.imread(left_img)
    img_right = cv2.imread(right_img)
    gray_left = cv2.cvtColor(img_left, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(img_right, cv2.COLOR_BGR2GRAY)

    # Find corners
    ret_left, corners_left = cv2.findChessboardCorners(gray_left, CHECKERBOARD, None)
    ret_right, corners_right = cv2.findChessboardCorners(gray_right, CHECKERBOARD, None)

    if ret_left and ret_right:
        objpoints.append(objp)

        # Refine corner positions
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners_left = cv2.cornerSubPix(gray_left, corners_left, (11, 11), (-1, -1), criteria)
        corners_right = cv2.cornerSubPix(gray_right, corners_right, (11, 11), (-1, -1), criteria)

        imgpoints_left.append(corners_left)
        imgpoints_right.append(corners_right)
        valid_pairs += 1
        print(f"✓ {left_img} - Valid")
    else:
        print(f"✗ {left_img} - Corners not found, skipping")

print(f"\n{valid_pairs}/{len(left_images)} pairs are valid for calibration")

if valid_pairs < 10:
    print("\n⚠ WARNING: Less than 10 valid pairs!")
    print("Calibration may be poor quality. Consider capturing more images.")
    response = input("Continue anyway? (y/n): ")
    if response.lower() != 'y':
        exit()

# Calibrate individual cameras
print("\n" + "=" * 60)
print("Step 1/3: Calibrating LEFT camera...")
img_shape = gray_left.shape[::-1]

ret_left, K_left, dist_left, rvecs_left, tvecs_left = cv2.calibrateCamera(
    objpoints, imgpoints_left, img_shape, None, None)
print(f"✓ Left camera calibration error: {ret_left:.4f} pixels")

print("\nStep 2/3: Calibrating RIGHT camera...")
ret_right, K_right, dist_right, rvecs_right, tvecs_right = cv2.calibrateCamera(
    objpoints, imgpoints_right, img_shape, None, None)
print(f"✓ Right camera calibration error: {ret_right:.4f} pixels")

# Stereo calibration
print("\nStep 3/3: Stereo calibration (finding relationship between cameras)...")
flags = cv2.CALIB_FIX_INTRINSIC
criteria_stereo = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5)

ret_stereo, K_left, dist_left, K_right, dist_right, R, T, E, F = cv2.stereoCalibrate(
    objpoints, imgpoints_left, imgpoints_right,
    K_left, dist_left, K_right, dist_right,
    img_shape, criteria=criteria_stereo, flags=flags)

print(f"✓ Stereo calibration error: {ret_stereo:.4f} pixels")

# Stereo rectification
print("\nComputing rectification transforms...")
R_left, R_right, P_left, P_right, Q, roi_left, roi_right = cv2.stereoRectify(
    K_left, dist_left, K_right, dist_right,
    img_shape, R, T, alpha=0)

# Calculate baseline (distance between cameras)
baseline = np.linalg.norm(T)
focal_length = P_left[0, 0]

print("\n" + "=" * 60)
print("CALIBRATION RESULTS")
print("=" * 60)
print(f"Reprojection error: {ret_stereo:.4f} pixels (lower is better)")
print(f"Baseline (camera distance): {baseline * 1000:.1f} mm")
print(f"Focal length: {focal_length:.1f} pixels")
print(f"Image size: {img_shape[0]}x{img_shape[1]}")

# Quality assessment
if ret_stereo < 0.5:
    quality = "EXCELLENT"
elif ret_stereo < 1.0:
    quality = "GOOD"
elif ret_stereo < 2.0:
    quality = "ACCEPTABLE"
else:
    quality = "POOR - consider recalibrating"
print(f"Calibration quality: {quality}")

# Save calibration
print("\n" + "=" * 60)
np.savez('stereo_calibration.npz',
         K_left=K_left, dist_left=dist_left,
         K_right=K_right, dist_right=dist_right,
         R=R, T=T, R_left=R_left, R_right=R_right,
         P_left=P_left, P_right=P_right, Q=Q,
         img_shape=img_shape)

print("✓ Calibration saved to: stereo_calibration.npz")
print("=" * 60)
print("\nNext step: Run stereo_depth.py to capture live depth!")