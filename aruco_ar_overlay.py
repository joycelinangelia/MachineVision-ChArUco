import cv2
import numpy as np

# === 1. Load camera parameters ===
with np.load("camera_parameters.npz") as X:
    camera_matrix, dist_coeffs = [X[i] for i in ('camera_matrix', 'dist_coeffs')]

# === 2. Load 6 video overlay ===
overlay_videos = [cv2.VideoCapture(f"{i}.mp4") for i in range(1, 7)]

# === 3. Setup ArUco dictionary & detector ===
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_7X7_50)  # Pastikan sesuai dengan marker yang digunakan
parameters = cv2.aruco.DetectorParameters_create()

# === 4. Open video utama ===
cap = cv2.VideoCapture("ArUco_marker.mp4")

# === 5. Setup output video writer (untuk menyimpan hasil video) ===
output_filename = "output_video.mp4"
fourcc = cv2.VideoWriter_fourcc(*'XVID')  # Gunakan codec XVID atau MJPG yang lebih umum
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out_video = cv2.VideoWriter(output_filename, fourcc, 30.0, (frame_width, frame_height))

# === 6. Durasi video output yang diinginkan (20 detik) ===
target_duration = 20  # Detik
fps_main_video = cap.get(cv2.CAP_PROP_FPS)  # Frame per detik video utama
frame_count_target = int(target_duration * fps_main_video)  # Hitung jumlah frame yang setara dengan 20 detik

frame_counter = 0  # Untuk melacak durasi

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # === 7. Deteksi marker ===
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = cv2.aruco.detectMarkers(gray, aruco_dict, parameters=parameters)

    if ids is not None:
        ids = ids.flatten()
        for corner, marker_id in zip(corners, ids):
            if 1 <= marker_id <= 6:
                overlay_cap = overlay_videos[marker_id - 1]
                
                # Mengulang atau memotong video overlay agar durasinya 20 detik
                current_frame = int(overlay_cap.get(cv2.CAP_PROP_POS_FRAMES))
                total_frames = int(overlay_cap.get(cv2.CAP_PROP_FRAME_COUNT))
                
                # Mengulang video jika frame saat ini lebih besar atau sama dengan jumlah total frame
                if current_frame >= total_frames:
                    overlay_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    current_frame = 0
                
                # Baca frame overlay
                ret_vid, overlay = overlay_cap.read()

                if not ret_vid:
                    continue

                # === 8. Flip video overlay ke bawah (vertikal flip) ===
                overlay_flipped = cv2.flip(overlay, 0)  # Flip secara vertikal

                # === 9. Zoom out: resize overlay video ===
                scale_factor = 0.8  # Tentukan seberapa besar zoom out yang diinginkan
                h, w = overlay_flipped.shape[:2]
                new_w = int(w * scale_factor)
                new_h = int(h * scale_factor)
                overlay_resized = cv2.resize(overlay_flipped, (new_w, new_h))

                # === 10. Homografi dan mapping ke marker ===
                pts_dst = np.array(corner[0], dtype="float32")
                pts_src = np.array([[0, 0], [new_w, 0], [new_w, new_h], [0, new_h]], dtype="float32")
                M = cv2.getPerspectiveTransform(pts_src, pts_dst)
                warped = cv2.warpPerspective(overlay_resized, M, (frame.shape[1], frame.shape[0]))

                # === 11. Masking dan overlay ke frame asli ===
                mask = np.zeros((frame.shape[0], frame.shape[1]), dtype=np.uint8)
                cv2.fillConvexPoly(mask, pts_dst.astype(int), 255)
                warped_masked = cv2.bitwise_and(warped, warped, mask=mask)
                frame_masked = cv2.bitwise_and(frame, frame, mask=cv2.bitwise_not(mask))
                frame = cv2.add(frame_masked, warped_masked)

    # === 12. Tampilkan hasil ===
    cv2.imshow("AR Overlay", frame)

    # === 13. Simpan frame yang sudah dimodifikasi ===
    out_video.write(frame)
    frame_counter += 1

    # Jika sudah mencapai durasi 20 detik (frame_count_target), keluar dari loop
    if frame_counter >= frame_count_target:
        break

    # Tekan 'q' untuk keluar dari tampilan video
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# === 14. Cleanup ===
cap.release()
for v in overlay_videos:
    v.release()
out_video.release()
cv2.destroyAllWindows()

print("Video selesai diproses dan disimpan.")
