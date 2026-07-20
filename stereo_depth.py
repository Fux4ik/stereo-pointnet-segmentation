# stereo_depth_tunable.py
import numpy as np
import cv2

# Load calibration
calib = np.load('stereo_calibration.npz')
K_left = calib['K_left']
dist_left = calib['dist_left']
K_right = calib['K_right']
dist_right = calib['dist_right']
R_left = calib['R_left']
R_right = calib['R_right']
P_left = calib['P_left']
P_right = calib['P_right']
Q = calib['Q']
img_shape = tuple(calib['img_shape'])

# Initialize cameras
cap_left = cv2.VideoCapture(0)
cap_right = cv2.VideoCapture(1)

# Check if cameras opened successfully
if not cap_left.isOpened():
    print("❌ ERROR: Cannot open left camera (index 0)")
    exit()
if not cap_right.isOpened():
    print("❌ ERROR: Cannot open right camera (index 1)")
    exit()

print("✓ Both cameras opened successfully")

cap_left.set(cv2.CAP_PROP_FRAME_WIDTH, img_shape[0])
cap_left.set(cv2.CAP_PROP_FRAME_HEIGHT, img_shape[1])
cap_right.set(cv2.CAP_PROP_FRAME_WIDTH, img_shape[0])
cap_right.set(cv2.CAP_PROP_FRAME_HEIGHT, img_shape[1])

# FIX #1: Use alpha=1 to reduce zoom
R_left_new, R_right_new, P_left_new, P_right_new, Q_new, roi_left, roi_right = cv2.stereoRectify(
    K_left, dist_left, K_right, dist_right,
    img_shape, calib['R'], calib['T'], alpha=1)  # Changed from 0 to 1ы

# Rectification maps with new parameters
map_left_x, map_left_y = cv2.initUndistortRectifyMap(
    K_left, dist_left, R_left_new, P_left_new, img_shape, cv2.CV_32FC1)
map_right_x, map_right_y = cv2.initUndistortRectifyMap(
    K_right, dist_right, R_right_new, P_right_new, img_shape, cv2.CV_32FC1)


# FIX #2: Better SGBM parameters for indoor scenes
def create_stereo_matcher(numDisparities=16 * 10, blockSize=5):
    return cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=numDisparities,
        blockSize=blockSize,
        P1=8 * 3 * blockSize ** 2,
        P2=32 * 3 * blockSize ** 2,
        disp12MaxDiff=1,
        uniquenessRatio=10,  # Lower = more permissive
        speckleWindowSize=200,  # Larger = smoother
        speckleRange=2,  # Lower = stricter
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
    )


stereo = create_stereo_matcher()

# Trackbars for tuning
cv2.namedWindow('Settings')
cv2.createTrackbar('numDisp', 'Settings', 10, 20, lambda x: None)  # Start at 5 (80 disparities)
cv2.createTrackbar('blockSize', 'Settings', 7, 25, lambda x: None)  # Start at 7
cv2.createTrackbar('minDisp', 'Settings', 0, 100, lambda x: None)  # 0 to 100

print("=" * 60)
print("STEREO DEPTH - TUNABLE VERSION")
print("=" * 60)
print("Adjust sliders to improve depth quality")
print("  numDisp - Higher for farther objects (but slower)")
print("  blockSize - Larger for smoother but less detail")
print("  minDisp - Adjust if depth is clipped")
print("\nControls: 's' = save, 'q' = quit")
print("=" * 60)

save_count = 0

while True:
    ret_left, frame_left = cap_left.read()
    ret_right, frame_right = cap_right.read()

    if not ret_left:
        print("❌ ERROR: Cannot read from left camera")
        break
    if not ret_right:
        print("❌ ERROR: Cannot read from right camera")
        break

    # Rectify
    rect_left = cv2.remap(frame_left, map_left_x, map_left_y, cv2.INTER_LINEAR)
    rect_right = cv2.remap(frame_right, map_right_x, map_right_y, cv2.INTER_LINEAR)

    # Get current trackbar values
    numDisp = cv2.getTrackbarPos('numDisp', 'Settings')
    blockSize = cv2.getTrackbarPos('blockSize', 'Settings')
    minDisp = cv2.getTrackbarPos('minDisp', 'Settings')

    # Ensure valid values
    numDisp = max(1, numDisp) * 16  # Must be divisible by 16
    blockSize = max(5, blockSize)
    if blockSize % 2 == 0:  # Must be odd
        blockSize += 1

    # Update stereo matcher
    stereo.setNumDisparities(numDisp)
    stereo.setBlockSize(blockSize)
    stereo.setMinDisparity(minDisp)

    # Convert to grayscale
    gray_left = cv2.cvtColor(rect_left, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(rect_right, cv2.COLOR_BGR2GRAY)

    # Compute disparity
    disparity = stereo.compute(gray_left, gray_right).astype(np.float32) / 16.0

    # Visualize
    disparity_vis = cv2.normalize(disparity, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    disparity_color = cv2.applyColorMap(disparity_vis, cv2.COLORMAP_JET)

    # Show parameters on image
    text = f"numDisp:{numDisp} blockSize:{blockSize} minDisp:{minDisp}"
    cv2.putText(disparity_color, text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # Add helpful tip
    tip = "TIP: Place textured object 40-80cm from cameras"
    cv2.putText(disparity_color, tip, (10, disparity_color.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    # Show statistics
    valid_disparities = disparity[disparity > minDisp]
    if len(valid_disparities) > 0:
        avg_disp = valid_disparities.mean()
        # Calculate depth using calibration baseline
        baseline = np.linalg.norm(calib['T'])
        focal_length = calib['P_left'][0, 0]
        baseline_focal = baseline * focal_length
        if avg_disp > 0:
            avg_depth = baseline_focal / avg_disp
            depth_text = f"Avg depth: {avg_depth:.2f}m"
        else:
            depth_text = "Avg depth: N/A"
    else:
        depth_text = "No valid depth - adjust parameters!"

    cv2.putText(disparity_color, depth_text, (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


    cv2.imshow('Left Camera', rect_right)
    cv2.imshow('Right Camera', rect_left)  # Show right camera too!
    cv2.imshow('Disparity Map', disparity_color)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('s'):
        points_3D = cv2.reprojectImageTo3D(disparity, Q_new)
        colors = cv2.cvtColor(rect_left, cv2.COLOR_BGR2RGB)

        mask = (disparity > minDisp) & (disparity < numDisp + minDisp)
        points = points_3D[mask]
        colors = colors[mask]

        # Filter by depth
        depth_mask = (points[:, 2] > 0.2) & (points[:, 2] < 10.0)
        points = points[depth_mask]
        colors = colors[depth_mask]

        save_count += 1
        filename = f'point_cloud_{save_count:03d}.npz'
        np.savez(filename, points=points, colors=colors)
        print(f"✓ Saved {filename} - {len(points):,} points | Params: numD={numDisp} blk={blockSize}")

    elif key == ord('q'):
        break

cap_left.release()
cap_right.release()
cv2.destroyAllWindows()