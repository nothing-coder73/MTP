import cv2
import numpy as np
import os

# ========= PARAMETERS =========
VIDEO_PATH = "videos/pick_place/4.avi"   # <-- Change this to your video path
OUTPUT_DIR = "flow_frames"       # Folder where flow frames will be saved
IMAGE_SIZE = 224                 # Resize flow images to I3D input resolution

# ========= FUNCTION =========
def save_optical_flow_frames(video_path, output_dir, image_size=224):
    cap = cv2.VideoCapture(video_path)
    prev_gray = None
    frame_idx = 0

    os.makedirs(output_dir, exist_ok=True)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if prev_gray is not None:
            # Compute Farneback optical flow
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray, gray,
                None,
                0.5, 3, 15, 3, 5, 1.2, 0
            )  # (H, W, 2)

            # Resize flow
            flow_resized = cv2.resize(flow, (image_size, image_size))

            # Convert flow to HSV for visualization
            hsv = np.zeros((image_size, image_size, 3), dtype=np.uint8)
            mag, ang = cv2.cartToPolar(flow_resized[..., 0], flow_resized[..., 1])
            hsv[..., 0] = ang * 180 / np.pi / 2
            hsv[..., 1] = 255
            hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)

            # Convert HSV to BGR for saving
            flow_bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

            # Save flow frame
            frame_name = os.path.join(output_dir, f"flow_{frame_idx:05d}.jpg")
            cv2.imwrite(frame_name, flow_bgr)

        prev_gray = gray
        frame_idx += 1

    cap.release()
    print(f"[INFO] Saved {frame_idx-1} flow frames in: {output_dir}")

# ========= RUN =========
save_optical_flow_frames(VIDEO_PATH, OUTPUT_DIR, IMAGE_SIZE)
