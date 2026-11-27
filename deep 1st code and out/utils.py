# utils.py
import os
import cv2
import numpy as np
from mtcnn import MTCNN
from PIL import Image
from tqdm import tqdm
import tensorflow as tf
from keras.preprocessing import image_dataset_from_directory
import matplotlib.pyplot as plt

detector = MTCNN()

# --------------------
# Video -> faces (images)
# --------------------
def extract_frames_and_crop_faces(video_path, out_folder, fps=1, face_min_size=20):
    """
    Extract frames at `fps` from video_path, detect faces with MTCNN, save crops into out_folder/<video_name>/
    Returns number of saved face images.
    """
    os.makedirs(out_folder, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("ERROR: couldn't open", video_path)
        return 0
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_interval = max(1, int(round(video_fps / fps)))
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    save_dir = os.path.join(out_folder, video_name)
    os.makedirs(save_dir, exist_ok=True)

    saved = 0
    frame_id = 0
    pbar = tqdm(total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), desc=f"Frames {video_name}")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_id % frame_interval == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            try:
                faces = detector.detect_faces(rgb)
            except Exception:
                faces = []
            for i, f in enumerate(faces):
                x, y, w, h = f['box']
                x, y = max(0, x), max(0, y)
                if w < face_min_size or h < face_min_size:
                    continue
                crop = rgb[y:y+h, x:x+w]
                if crop.size == 0:
                    continue
                # Save as jpg
                save_path = os.path.join(save_dir, f"{video_name}_f{frame_id}_{i}.jpg")
                cv2.imwrite(save_path, cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
                saved += 1
        frame_id += 1
        pbar.update(1)
    pbar.close()
    cap.release()
    return saved

def preprocess_videos_folder(input_root="raw_videos", output_root="processed_faces", fps=1):
    """
    Walk input_root expecting subfolders 'train/real', 'train/fake', 'val/real', 'val/fake' (or just train).
    Save crops to output_root/<split>/<label>/<video>/<images>
    """
    splits = []
    for root, dirs, files in os.walk(input_root):
        # root like raw_videos/train/real
        rel = os.path.relpath(root, input_root)
        parts = rel.split(os.sep)
        if len(parts) >= 2 and parts[0] in ("train", "val") and parts[1] in ("real", "fake"):
            splits.append(root)
    # fallback: if input_root contains 'real'/'fake' directly
    if not splits:
        for label in ("real", "fake"):
            p = os.path.join(input_root, label)
            if os.path.exists(p):
                splits.append(p)

    if not splits:
        print("No valid input structure found under", input_root)
        print("Expected raw_videos/train/real, raw_videos/train/fake, raw_videos/val/..., or raw_videos/real and raw_videos/fake.")
        return

    for path in splits:
        rel = os.path.relpath(path, input_root)
        parts = rel.split(os.sep)
        if len(parts) >= 2:
            split, label = parts[0], parts[1]
        else:
            split = "train"
            label = parts[0]
        dest_label_dir = os.path.join(output_root, split, label)
        os.makedirs(dest_label_dir, exist_ok=True)
        videos = [os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))]
        for v in videos:
            print(f"Processing {v} -> {split}/{label}")
            saved = extract_frames_and_crop_faces(v, os.path.join(dest_label_dir), fps=fps)
            print(f"Saved {saved} face images from {v}")

# --------------------
# TF Dataset helper (fast)
# --------------------
def make_dataset_tf(directory, image_size=(299,299), batch_size=32, subset=None, validation_split=None, shuffle=True, seed=123):
    """
    Returns a tf.data.Dataset from a directory organized as:
      directory/
        real/
        fake/
    If you pass validation_split and subset ('training'/'validation'), it will split.
    """
    ds = image_dataset_from_directory(
        directory,
        labels='inferred',
        label_mode='binary',
        batch_size=batch_size,
        image_size=image_size,
        shuffle=shuffle,
        validation_split=validation_split,
        subset=subset,
        seed=seed
    )
    AUTOTUNE = tf.data.AUTOTUNE
    ds = ds.cache().prefetch(AUTOTUNE)
    return ds
