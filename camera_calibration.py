import cv2
import numpy as np

# 1. Setup ChArUco board (gunakan dictionary yang sesuai)
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_1000)
charuco_board = cv2.aruco.CharucoBoard_create(
    squaresX=5,
    squaresY=7,
    squareLength=0.04,
    markerLength=0.02,
    dictionary=aruco_dict
)

# 2. Detector Parameters
parameters = cv2.aruco.DetectorParameters_create()
parameters.adaptiveThreshWinSizeMin = 5
parameters.adaptiveThreshWinSizeMax = 45
parameters.adaptiveThreshWinSizeStep = 5
parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX

# 3. Storage
all_corners = []
all_ids = []
frame_size = None
valid_frames = 0

# 4. Process video (tanpa display)
cap = cv2.VideoCapture("CharUco_board.mp4")
frame_count = 0
good_needed = 50

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    if frame_count % 5 != 0:
        continue  # skip setiap 5 frame

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = cv2.aruco.detectMarkers(gray, aruco_dict, parameters=parameters)

    if ids is not None and len(ids) > 0:
        retval, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
            markerCorners=corners,
            markerIds=ids,
            image=gray,
            board=charuco_board
        )
        if retval is not None and retval > 10:
            all_corners.append(charuco_corners)
            all_ids.append(charuco_ids)
            frame_size = gray.shape[::-1]
            valid_frames += 1

    if valid_frames >= good_needed:
        break

cap.release()

# 5. Calibrate
if valid_frames >= 5:
    ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.aruco.calibrateCameraCharuco(
        charucoCorners=all_corners,
        charucoIds=all_ids,
        board=charuco_board,
        imageSize=frame_size,
        cameraMatrix=None,
        distCoeffs=None
    )

    print("\nCamera Matrix:\n", camera_matrix)
    print("\nDistortion Coefficients:\n", dist_coeffs)
    print(f"\nValid frames used for calibration: {valid_frames}")

    # Reprojection error
    total_error = 0
    total_points = 0
    for i in range(len(all_corners)):
        imgpoints2, _ = cv2.projectPoints(
            charuco_board.chessboardCorners[all_ids[i].flatten()],
            rvecs[i],
            tvecs[i],
            camera_matrix,
            dist_coeffs
        )
        error = cv2.norm(all_corners[i], imgpoints2, cv2.NORM_L2)
        total_error += error**2
        total_points += len(all_ids[i])

    mean_error = np.sqrt(total_error / total_points)
    print(f"\nMean Reprojection Error: {mean_error:.4f} pixels")

    # ⬇️ Tambahan: Simpan hasil kalibrasi
    np.savez("camera_parameters.npz", camera_matrix=camera_matrix, dist_coeffs=dist_coeffs)
    print("\nSaved as 'camera_parameters.npz'")

else:
    print("Calibration failed. Not enough valid detections.")
