import cv2
import os
import numpy as np
from tqdm import tqdm
from multiprocessing import Process, Manager
import shutil
import torch
import torchvision.transforms as transforms
import sys
import torchvision.transforms.functional as F
import subprocess
import json
from natsort import natsorted  # Import for natural sorting

# Add script path for post-processing
scripts = [
    "D:/Vaibhav Hacker/Desktop/MTP/Final_MSTCN_repo/final_main.py"
]

sys.path.append('D:/Vaibhav Hacker/Desktop/MTP/pytorch-i3d')
from pytorch_i3d import InceptionI3d

# === STEP 0: Task Code Input and Directory Setup ===
TASK_CODES = {
    'ppl': 'Pick and place',
    'ppo': 'Pick and pour',
    'pst': 'Pick and stack',
    'pgi': 'Pick and give',
    'mop': 'Mopping'
}

# --- CONFIGURATION ---
pwd_dir = os.getcwd()
FRAMES_FOLDER = os.path.join(pwd_dir, "frames")
RGB_FEATURE_FOLDER = os.path.join(pwd_dir, "rgb_features")
FLOW_FEATURE_FOLDER = os.path.join(pwd_dir, "flow_features")
COMBINED_FEATURES_FOLDER = os.path.join(pwd_dir, "combined_features")
FOLDERS = [RGB_FEATURE_FOLDER, FLOW_FEATURE_FOLDER, COMBINED_FEATURES_FOLDER]

npy_file_paths = {}

# --- CLEANUP ---
def clean_folders(npy_file_paths):
    for folder in FOLDERS:
        npy_file_paths[folder] = os.path.join(folder, 'test.npy')
    for folder in FOLDERS:
        if os.path.exists(folder):
            print("Emptying")
            shutil.rmtree(folder)
        os.makedirs(folder)
        print(f"Directory prepared: {folder}")
    if os.path.exists(FRAMES_FOLDER):
        print("Emptying")
        shutil.rmtree(FRAMES_FOLDER)
    os.makedirs(FRAMES_FOLDER)
    print(f"Directory prepared: {FRAMES_FOLDER}")

# --- STEP 1: Capture Video and Save Frames ---
def get_next_index(directory, extension=".avi"):
    existing_files = [f for f in os.listdir(directory) if f.endswith(extension)]
    indices = []
    for file in existing_files:
        try:
            index = int(os.path.splitext(file)[0])
            indices.append(index)
        except ValueError:
            continue
    return max(indices) + 1 if indices else 1

def capture_video(task_video_dir, video_index):
    cap = cv2.VideoCapture(0)
    frame_count = 0
    print("Recording... Press 'q' to stop.")

    # Ensure target directory exists
    os.makedirs(task_video_dir, exist_ok=True)

    # Determine next filename
    video_filename = f"{video_index}.avi"
    video_path = os.path.join(task_video_dir, video_filename)

    # Define codec and writer
    fourcc = cv2.VideoWriter_fourcc(*'XVID')  # '.avi' format
    fps = 30
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(video_path, fourcc, fps, (frame_width, frame_height))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Save frame as image
        frame_path = os.path.join(FRAMES_FOLDER, f"frame_{frame_count:05d}.jpg")
        cv2.imwrite(frame_path, frame)

        # Write frame to video
        out.write(frame)

        # Display
        cv2.imshow('Recording', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        frame_count += 1

    cap.release()
    out.release()
    cv2.destroyAllWindows()

    print(f"Saved {frame_count} frames.")
    print(f"Video saved to: {video_path}")

# --- STEP 2: Extract RGB Features ---  # <unchanged>
def extract_rgb_features(npy_file_paths):
    print(npy_file_paths)
    MODEL_PATH = 'D:/Vaibhav Hacker/Desktop/MTP/pytorch-i3d/models/rgb_imagenet.pt'
    IMAGE_SIZE = 224 
    transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)
    ])

    # ========== LOAD I3D MODEL ==========
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    i3d = InceptionI3d(400, in_channels=3)
    i3d.load_state_dict(torch.load(MODEL_PATH))
    i3d.to(device)
    i3d.eval()
    frame_files = sorted(os.listdir(FRAMES_FOLDER))
    frames = []
    for frame in tqdm(frame_files, desc="Extracting RGB Features"):
    # for frame in frame_files:
        # print(frame)
        frame= os.path.join(FRAMES_FOLDER, frame)
        frame=cv2.imread(frame)
        # frame_path = os.path.join(FRAMES_FOLDER, frame_file)
        # img = cv2.imread(frame_path)

        # # Simple RGB feature extraction: flatten and normalize
        # features = img.flatten() / 255.0
        
        # # Save features
        # np.save(os.path.join(RGB_FEATURE_FOLDER, frame_file.replace(".jpg", ".npy")), features)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil = transforms.ToPILImage()(frame)
        frame = transform(pil)
        frames.append(frame)
    frames = torch.stack(frames)  # shape: (T, C, H, W)
    frames = frames.permute(1, 0, 2, 3)  # (C, T, H, W)

    with torch.no_grad():
        features = i3d.extract_features(frames.unsqueeze(0).to(device))  # (1, 1024, T//8)
        features = features.squeeze().permute(1, 0).cpu().numpy()        # (T//8, 1024)
    print(npy_file_paths)
    np.save(npy_file_paths[RGB_FEATURE_FOLDER], features)
    print(f"Saved: {RGB_FEATURE_FOLDER}")

# --- STEP 3: Extract Flow Features ---  # <unchanged>
def extract_flow_features(npy_file_paths):
    frame_files = sorted(os.listdir(FRAMES_FOLDER))
    prev_gray = None
    MODEL_PATH = 'D:/Vaibhav Hacker/Desktop/MTP/pytorch-i3d/models/flow_imagenet.pt'
    FPS = 30
    IMAGE_SIZE = 224
    device = torch.device("cuda")

    i3d = InceptionI3d(400, in_channels=2)  # Flow has 2 channels
    i3d.load_state_dict(torch.load(MODEL_PATH))
    i3d.to(device)
    i3d.eval()

    prev_gray = None
    flow_frames = []

    for frame in tqdm(frame_files, desc="Extracting Flow Features"):
    # for frame in frame_files:
        # print(frame)
        frame= os.path.join(FRAMES_FOLDER, frame)
        frame=cv2.imread(frame)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if prev_gray is not None:
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray, gray,
                None,
                0.5, 3, 15, 3, 5, 1.2, 0
            )  # shape: (H, W, 2)

            # Resize and normalize flow
            flow = cv2.resize(flow, (IMAGE_SIZE, IMAGE_SIZE))
            flow_tensor = torch.from_numpy(flow).permute(2, 0, 1).float() / 255.0  # (2, H, W)
            flow_tensor = F.normalize(flow_tensor, mean=[0.5, 0.5], std=[0.5, 0.5])
            flow_frames.append(flow_tensor)

        prev_gray = gray

    if len(flow_frames) < 1:
        print(f"[WARNING] Skipping {FRAMES_FOLDER} due to too few frames.")
        return

    frames = torch.stack(flow_frames)  # (T, 2, H, W)
    frames = frames.permute(1, 0, 2, 3)  # (2, T, H, W)

    with torch.no_grad():
        features = i3d.extract_features(frames.unsqueeze(0).to(device))  # (1, 1024, T//8)
        features = features.squeeze().permute(1, 0).cpu().numpy()        # (T//8, 1024)

    np.save(npy_file_paths[FLOW_FEATURE_FOLDER], features)
    print(f" Saved: {FLOW_FEATURE_FOLDER}")

# --- STEP 4: Combine RGB and Flow Features ---  # <unchanged>
def combine_features(npy_file_paths, features_dir, index):
    rgb_feat = np.load(npy_file_paths[RGB_FEATURE_FOLDER])   # shape: (T, 1024)
    flow_feat = np.load(npy_file_paths[FLOW_FEATURE_FOLDER]) # shape: (T, 1024)

    if rgb_feat.shape != flow_feat.shape:
        last_flow = flow_feat[-1:]
        flow_feat = np.concatenate([flow_feat, last_flow], axis=0)

        # raise ValueError(f"Shape mismatch: RGB {rgb_feat.shape}, Flow {flow_feat.shape}")
    
    feature_filename = f"{index}.npy"
    features_dir = os.path.join(features_dir, feature_filename)

    combined = np.concatenate((rgb_feat, flow_feat), axis=1)  # shape: (T, 2048)
    combined = combined.T
    np.save(npy_file_paths[COMBINED_FEATURES_FOLDER], combined)
    np.save(features_dir, combined)
    print(f"Combined feature saved to: {COMBINED_FEATURES_FOLDER}")
    print(np.shape(combined))

# --- STEP 5: Extract Pattern from Output Labels File ---  # <unchanged>
def extract_pattern(txt_file_path):
    with open(txt_file_path, 'r') as f:
        labels = f.read().splitlines()

    pattern = []
    previous_label = None

    for label in labels:
        if label != previous_label:
            pattern.append(label)
            previous_label = label

    # Print the pattern nicely
    print(" -> ".join(pattern))

    # Return the pattern as a list
    return pattern[1:]

def load_frames(folder_path):
    return sorted([os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.endswith(".jpg")])


def save_annotations(output_path, annotations):
    if annotations:  # Save only if there are annotations
        with open(output_path, 'w') as f:
            json.dump(annotations, f, indent=4)
        print(f"Annotations saved to {output_path}")
    else:
        print(f"No annotations to save for {output_path}")


def annotate(frame_paths, output_path):
    stop_script = False # Use a global variable to end the process immediately
    current_frame_idx = 0
    start_frame = 0
    annotations = []
    
    label_input = ""
    editing_label = False

    while not stop_script:  # Check if the script should stop
        frame = cv2.imread(frame_paths[current_frame_idx])
        display_text = f"Frame {current_frame_idx + 1}/{len(frame_paths)}"

        cv2.putText(frame, display_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, "Controls: . (Next), , (Previous), Enter (Label), ` (Save), \\ (Stop), ESC (Exit)", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"Current Label: {label_input}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        if editing_label:
            cv2.putText(frame, "Enter Label (Press Enter when done):", (10, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        cv2.imshow("Frame Annotation Tool", frame)
        key = cv2.waitKey(0)

        if key == 27:  # ESC key
            print("Exiting annotation.")
            break
        elif key == ord("\\"):  # Stop annotating
            print("User requested to stop annotating.")
            stop_script = True
            break
        elif key == ord("."):  # Next frame
            current_frame_idx = min(current_frame_idx + 1, len(frame_paths) - 1)
        elif key == ord(","):  # Previous frame
            current_frame_idx = max(current_frame_idx - 1, 0)
        elif key == 13:  # Enter
            if not editing_label:
                editing_label = True
            else:
                if label_input.strip():
                    end_frame = current_frame_idx
                    annotations.append({
                        "subtask": label_input,
                        "start_frame": start_frame,
                        "end_frame": end_frame
                    })
                    print(f"Sub-task '{label_input}' recorded: start={start_frame}, end={end_frame}")
                    start_frame = end_frame + 1
                    label_input = ""
                    editing_label = False
                    current_frame_idx = min(current_frame_idx + 1, len(frame_paths) - 1)
        elif key == ord("`"):  # Save
            save_annotations(output_path, annotations)
            print("Progress saved.")
        elif editing_label:  # Label input
            if key == 8:  # Backspace
                label_input = label_input[:-1]
            elif key != 13:
                label_input += chr(key)

    if not stop_script:  # Save annotations only if the process wasn't stopped
        save_annotations(output_path, annotations)
    else:
        print("Annotation stopped. Not saving annotations for this video.")
    cv2.destroyAllWindows()

# Load frames for annotation
def start_annotation(video_filename, annotations_file):
    frame_paths = load_frames(FRAMES_FOLDER)
    if not frame_paths:
        print(f"No frames found for {video_filename}.")
    else:
        annotate(frame_paths, annotations_file)

# --- MAIN PIPELINE ---
if __name__ == "__main__":
    manager = Manager()
    npy_file_paths = manager.dict()

    print("Enter the task code from the following options:")
    for code, task in TASK_CODES.items():
        print(f"{code} : {task}")

    task_code = input("Task code: ").strip().lower()

    if task_code not in TASK_CODES:
        print("Invalid task code. Exiting.")
        exit(1)

    # Set up directory structure using task code
    main_dir = os.getcwd()
    task_video_dir = os.path.join(main_dir, "testing", "testing_videos", task_code)
    os.makedirs(task_video_dir, exist_ok=True)

    index = get_next_index(task_video_dir)

    annotation_base_folder = os.path.join(main_dir, "testing", "testing_labels", task_code)
    os.makedirs(annotation_base_folder, exist_ok=True)
    annotations_file = os.path.join(annotation_base_folder, f"{index}.json")

    clean_folders(npy_file_paths)
    capture_video(task_video_dir, index)

    video_filename = os.path.join(task_video_dir, f"{index}.avi")
                              
    p1 = Process(target=extract_rgb_features, args=(npy_file_paths,))
    p2 = Process(target=extract_flow_features, args=(npy_file_paths,))
    p3 = Process(target=start_annotation, args=(video_filename, annotations_file,))
    p1.start()
    p2.start()
    p3.start()
    p1.join()
    p2.join()
    p3.join()

    features_dir = os.path.join(main_dir, "testing", "features", task_code)
    os.makedirs(features_dir, exist_ok=True)
    combine_features(npy_file_paths, features_dir, index)

    print("\n✅ All steps completed successfully! Features saved in 'combined_features' folder.")
    for script in scripts:
        print(f" Running {script}...")
        result = subprocess.run(["python", script], capture_output=True, text=True)
        print(f"Output of {script}:\n{result.stdout}")
        if result.stderr:
            print(f"Error in {script}:\n{result.stderr}")
        print("="*50)

    pred_txt_path = os.path.join(main_dir, "results", "test")
    txt_dir = os.path.join(main_dir, "testing", "testing_results", task_code)
    os.makedirs(txt_dir, exist_ok=True)

    # Define destination file path with the current index
    txt_file_path = os.path.join(txt_dir, f"{index}.txt")

    # Copy the test result file to the destination with a new name
    try:
        shutil.copyfile(pred_txt_path, txt_file_path)
        print(f"✅ Copied result to: {txt_file_path}")
    except FileNotFoundError:
        print(f"❌ Source file not found: {pred_txt_path}")
        exit(1)
    except Exception as e:
        print(f"❌ Error copying file: {e}")
        exit(1)
    
    subtask_list = extract_pattern(txt_file_path)
    print("\nSubtask list:", subtask_list)
