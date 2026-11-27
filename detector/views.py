import logging
import sys
import uuid
from functools import lru_cache
from pathlib import Path

from django.conf import settings
from django.contrib import messages
from django.core.files.storage import default_storage
from django.shortcuts import redirect, render
from django.views.decorators.http import require_http_methods
from django.contrib.auth.decorators import login_required
from django.utils.text import get_valid_filename


logger = logging.getLogger(__name__)
AUDIO_DIR = settings.BASE_DIR / "audio-deepfake-detection"
VIDEO_DIR = settings.BASE_DIR / "deep 1st code and out"
AUDIO_EXTENSIONS = {"wav", "mp3", "flac", "ogg", "m4a"}
VIDEO_EXTENSIONS = {"mp4", "mov", "avi", "mkv", "webm"}
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_AUDIO_DURATION_SECONDS = 60


@require_http_methods(["GET"])
def home(request):
    return render(request, "detector/home.html")


def _save_upload(upload, kind):
    suffix = Path(upload.name).suffix.lower()
    safe_name = get_valid_filename(Path(upload.name).stem)[:80] or "upload"
    relative_path = f"uploads/{kind}/{uuid.uuid4().hex}_{safe_name}{suffix}"
    saved_path = default_storage.save(relative_path, upload)
    return Path(default_storage.path(saved_path))


def _valid_upload(upload, extensions):
    return upload and Path(upload.name).suffix.lower().lstrip(".") in extensions


def _delete_upload(path):
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.exception("Could not delete temporary upload %s", path)


def _split_audio(audio, chunk_length):
    if chunk_length <= 0:
        raise ValueError("Audio chunk length must be positive.")
    if len(audio) == 0:
        return []

    import numpy as np

    chunks = []
    for start in range(0, len(audio), chunk_length):
        chunk = audio[start : start + chunk_length]
        if len(chunk) < chunk_length:
            chunk = np.pad(chunk, (0, chunk_length - len(chunk)))
        chunks.append(chunk)
    return chunks


@login_required
@require_http_methods(["GET", "POST"])
def audio_detector(request):
    context = {"result": None, "score": None, "filename": None}
    if request.method == "POST":
        upload = request.FILES.get("file")
        if not upload or not upload.name:
            messages.error(request, "Choose an audio file to analyze.")
            return redirect("audio")
        if not _valid_upload(upload, AUDIO_EXTENSIONS):
            messages.error(request, "Unsupported audio format.")
            return redirect("audio")
        if upload.size > MAX_UPLOAD_BYTES:
            messages.error(request, "Audio files must be 50 MB or smaller.")
            return redirect("audio")

        saved_path = None
        try:
            context["filename"] = upload.name
            saved_path = _save_upload(upload, "audio")
            result, score = _analyze_audio(saved_path)
            context["result"] = result
            context["score"] = score
        except Exception:
            logger.exception("Audio analysis failed")
            messages.error(
                request,
                "Audio analysis failed. Check the server log for details.",
            )
        finally:
            if saved_path is not None:
                _delete_upload(saved_path)

    return render(request, "detector/audio.html", context)


@lru_cache(maxsize=1)
def _audio_runtime():
    audio_path = str(AUDIO_DIR)
    if audio_path not in sys.path:
        sys.path.insert(0, audio_path)

    import numpy as np
    import torch
    from audio_utils import load_audio
    from feature_extraction import extract_ast, extract_logmel
    from model.cnn_ast_model import CNN_AST_Model

    model_path = AUDIO_DIR / "model" / "cnn_ast_final.pth"
    threshold_path = AUDIO_DIR / "model" / "best_threshold.npy"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CNN_AST_Model().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    return (
        np,
        torch,
        load_audio,
        extract_logmel,
        extract_ast,
        model,
        device,
        float(np.load(threshold_path)),
    )


def _analyze_audio(path):
    (
        np,
        torch,
        load_audio,
        extract_logmel,
        extract_ast,
        model,
        device,
        threshold,
    ) = _audio_runtime()
    audio = load_audio(
        str(path),
        fixed_length=False,
        max_duration_seconds=MAX_AUDIO_DURATION_SECONDS,
    )
    chunk_length = 16000 * 4
    chunks = _split_audio(audio, chunk_length)
    if not chunks:
        raise ValueError("Audio file contains no samples.")

    segment_scores = []
    with torch.no_grad():
        for chunk in chunks:
            mel = torch.tensor(
                extract_logmel(chunk), dtype=torch.float32
            ).unsqueeze(0).to(device)
            ast = extract_ast(chunk).to(device)
            probability = torch.sigmoid(model(mel, ast)).item()
            segment_scores.append(probability)

    score = 0.7 * max(segment_scores) + 0.3 * float(np.mean(segment_scores))
    if 0.48 < score < 0.52:
        result = "UNCERTAIN"
    else:
        result = "FAKE" if score > threshold else "REAL"
    return result, score


@login_required
@require_http_methods(["GET", "POST"])
def video_detector(request):
    context = {"result": None}
    if request.method == "POST":
        upload = request.FILES.get("file")
        if not upload or not upload.name:
            messages.error(request, "Choose a video file to analyze.")
            return redirect("video")
        if not _valid_upload(upload, VIDEO_EXTENSIONS):
            messages.error(request, "Unsupported video format.")
            return redirect("video")
        if upload.size > MAX_UPLOAD_BYTES:
            messages.error(request, "Video files must be 50 MB or smaller.")
            return redirect("video")

        saved_path = None
        try:
            saved_path = _save_upload(upload, "video")
            if str(VIDEO_DIR) not in sys.path:
                sys.path.insert(0, str(VIDEO_DIR))
            from infer_fusion import predict_on_video

            context["result"] = predict_on_video(
                str(saved_path),
                model_path=str(VIDEO_DIR / "fusion_model.h5"),
                tmp_dir=str(settings.MEDIA_ROOT / "video-tmp"),
                fps=1,
            )
        except Exception:
            logger.exception("Video analysis failed")
            messages.error(
                request,
                "Video analysis failed. Check the server log for details.",
            )
        finally:
            if saved_path is not None:
                _delete_upload(saved_path)

    return render(request, "detector/video.html", context)
