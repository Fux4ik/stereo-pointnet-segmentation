# capture_calibration.py
import cv2
import os
import numpy as np

os.makedirs('calib_images', exist_ok=True)

# Checkerboard dimensions (internal corners)
CHECKERBOARD = (9, 6)  # Adjust to your checkerboard

cap_right = cv2.VideoCapture(0)
cap_left = cv2.VideoCapture(1)

count = 0
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

print("=" * 50)
print("STEREO CALIBRATION - IMAGE CAPTURE")
print("=" * 50)
print(f"Looking for checkerboard: {CHECKERBOARD[0]}x{CHECKERBOARD[1]} corners")
print("\nControls:")
print("  SPACE - Capture image pair (only when corners detected)")
print("  ESC   - Quit")
print("\nTips:")
print("  - Move checkerboard to different angles")
print("  - Capture 15-20 good pairs")
print("  - Green corners = ready to capture!")
print("=" * 50)

while True:
    ret_left, frame_left = cap_left.read()
    ret_right, frame_right = cap_right.read()

    if not ret_left or not ret_right:
        break

    # Convert to grayscale for corner detection
    gray_left = cv2.cvtColor(frame_left, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(frame_right, cv2.COLOR_BGR2GRAY)

    # Try to find checkerboard corners
    ret_left_chessboard, corners_left = cv2.findChessboardCorners(
        gray_left, CHECKERBOARD, None)
    ret_right_chessboard, corners_right = cv2.findChessboardCorners(
        gray_right, CHECKERBOARD, None)

    # Make copies for display
    display_left = frame_left.copy()
    display_right = frame_right.copy()

    # Check if both cameras see the checkerboard
    both_found = ret_left_chessboard and ret_right_chessboard

    if ret_left_chessboard:
        # Refine corner positions
        corners_left_refined = cv2.cornerSubPix(
            gray_left, corners_left, (11, 11), (-1, -1), criteria)

        # Draw corners (green if both found, yellow if only left)
        color = (0, 255, 0) if both_found else (0, 255, 255)
        cv2.drawChessboardCorners(
            display_left, CHECKERBOARD, corners_left_refined, ret_left_chessboard)

        # Show corner count
        cv2.putText(display_left, f"Corners: {len(corners_left)}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    else:
        cv2.putText(display_left, "Checkerboard NOT found",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    if ret_right_chessboard:
        # Refine corner positions
        corners_right_refined = cv2.cornerSubPix(
            gray_right, corners_right, (11, 11), (-1, -1), criteria)

        # Draw corners
        color = (0, 255, 0) if both_found else (0, 255, 255)
        cv2.drawChessboardCorners(
            display_right, CHECKERBOARD, corners_right_refined, ret_right_chessboard)

        cv2.putText(display_right, f"Corners: {len(corners_right)}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    else:
        cv2.putText(display_right, "Checkerboard NOT found",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # Status indicator
    if both_found:
        status_text = f"READY TO CAPTURE | Pairs saved: {count}"
        status_color = (0, 255, 0)
    else:
        status_text = f"Align checkerboard | Pairs saved: {count}"
        status_color = (0, 0, 255)

    # Add status bar to both images
    cv2.putText(display_left, status_text,
                (10, display_left.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
    cv2.putText(display_right, status_text,
                (10, display_right.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)

    # Show windowsq
    cv2.imshow('Right Camera', display_right)
    cv2.imshow('Left Camera', display_left)

    key = cv2.waitKey(1) & 0xFF

    if key == 32:  # SPACE bar
        if both_found:
            count += 1
            cv2.imwrite(f'calib_images/left{count:02d}.jpg', frame_left)
            cv2.imwrite(f'calib_images/right{count:02d}.jpg', frame_right)
            print(f"✓ Captured pair {count:02d} | "
                  f"Left: {len(corners_left)} corners, "
                  f"Right: {len(corners_right)} corners")

            # Brief flash to confirm capture
            cv2.waitKey(200)
        else:
            print("✗ Cannot capture - checkerboard not detected in both cameras!")

    elif key == 27:  # ESC
        break

cap_left.release()
cap_right.release()
cv2.destroyAllWindows()

print("\n" + "=" * 50)
print(f"✓ Capture complete: {count} pairs saved")
print("=" * 50)
if count >= 15:
    print("✓ Good! You have enough images for calibration")
    print("  Run: python stereo_calibration.py")
else:
    print(f"⚠ Warning: Only {count} pairs. Recommended: 15-20 pairs")
    print("  You can capture more or try calibration anyway")



