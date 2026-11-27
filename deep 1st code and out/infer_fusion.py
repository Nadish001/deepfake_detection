import os
from functools import lru_cache

import cv2
import numpy as np
from tqdm import tqdm
from keras.models import load_model
from keras.utils import custom_object_scope
from vit_keras import vit

MAX_VIDEO_DURATION_SECONDS = 120
MAX_VIDEO_FRAMES = 7200
MAX_FRAME_WIDTH = 3840
MAX_FRAME_HEIGHT = 2160

# ==========================================================
#  Safe model loader (registers ViT custom layers)
# ==========================================================
@lru_cache(maxsize=1)
def load_model_safe(path):
    """
    Load a model safely with vit_keras custom layers.
    """
    custom_objects = {
        "ClassToken": vit.layers.ClassToken,
        "AddPositionEmbs": vit.layers.AddPositionEmbs,
        "TransformerBlock": vit.layers.TransformerBlock,
    }

    with custom_object_scope(custom_objects):
        model = load_model(path, compile=False)
    return model


# ==========================================================
#  Frame preprocessing
# ==========================================================
def preprocess_frame(frame, target_size=(112, 112)):
    """
    Resize, normalize, and convert a frame to RGB.
    """
    frame = cv2.resize(frame, target_size)
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame = frame.astype("float32") / 255.0
    return frame


# ==========================================================
#  Core prediction function
# ==========================================================
def predict_on_video(video_path, model_path="fusion_model.h5", tmp_dir="uploads/tmp", fps=1):
    """
    Predict whether a video is REAL or FAKE using a fusion ViT model.
    """

    # -----------------------------
    # 1. Setup
    # -----------------------------
    os.makedirs(tmp_dir, exist_ok=True)

    print(f"[INFO] Loading model from: {model_path}")
    model = load_model_safe(model_path)

    input_shape = model.input_shape
    if isinstance(input_shape, list):
        if not input_shape:
            raise ValueError("Video model does not define an input shape.")
        input_shape = input_shape[0]
    if input_shape is None or len(input_shape) < 3:
        raise ValueError("Video model has an unsupported input shape.")
    input_height, input_width = input_shape[1:3]
    if input_height is None or input_width is None:
        target_size = (112, 112)
    else:
        target_size = (int(input_height), int(input_width))
    print(f"[INFO] Model expects input size: {target_size}")

    # -----------------------------
    # 2. Frame extraction
    # -----------------------------
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {video_path}")

    if not np.isfinite(fps) or fps <= 0:
        cap.release()
        raise ValueError("Frame sampling rate must be positive.")

    frames = []
    frame_rate = float(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not np.isfinite(frame_rate) or frame_rate <= 0 or total_frames <= 0:
        cap.release()
        raise ValueError("Video has invalid frame-rate or frame-count metadata.")
    if total_frames / frame_rate > MAX_VIDEO_DURATION_SECONDS:
        cap.release()
        raise ValueError(
            f"Videos must be {MAX_VIDEO_DURATION_SECONDS} seconds or shorter."
        )
    if total_frames > MAX_VIDEO_FRAMES:
        cap.release()
        raise ValueError(
            f"Videos must contain {MAX_VIDEO_FRAMES} frames or fewer."
        )
    if (
        frame_width <= 0
        or frame_height <= 0
        or frame_width > MAX_FRAME_WIDTH
        or frame_height > MAX_FRAME_HEIGHT
    ):
        cap.release()
        raise ValueError(
            f"Video resolution must not exceed "
            f"{MAX_FRAME_WIDTH}x{MAX_FRAME_HEIGHT}."
        )
    frame_interval = max(1, int(frame_rate / fps))

    print(f"[INFO] Extracting frames from {os.path.basename(video_path)}...")
    try:
        for i in tqdm(range(total_frames), desc="Frames"):
            ret, frame = cap.read()
            if not ret:
                break
            if i % frame_interval == 0:
                frames.append(preprocess_frame(frame, target_size=target_size))
    finally:
        cap.release()

    if len(frames) == 0:
        raise ValueError("No frames extracted. Check video format or FPS setting.")

    frames = np.array(frames)
    print(f"[INFO] Total frames processed: {len(frames)}")

    # -----------------------------
    # 3. Prediction
    # -----------------------------
    print("[INFO] Running predictions...")
    preds = np.asarray(model.predict(frames, verbose=0))
    if preds.ndim == 0 or preds.shape[0] != len(frames):
        raise ValueError("Video model returned an unexpected number of scores.")
    if preds.ndim > 1:
        preds = preds.reshape(len(frames), -1)[:, 0]
    if not np.isfinite(preds).all():
        raise ValueError("Video model returned non-finite prediction scores.")

    avg_pred = float(np.mean(preds))
    label = "FAKE" if avg_pred >= 0.5 else "REAL"

    print(f"[RESULT] Average prediction: {avg_pred:.4f} → {label}")
    return label
