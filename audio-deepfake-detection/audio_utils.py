import os
import numpy as np
import librosa
import soundfile as sf

# ---------------- CONFIG ----------------
SR = 16000
DURATION = 4
MAX_LEN = SR * DURATION

ALLOWED_EXTENSIONS = {
    "wav", "flac", "mp3", "mpeg", "m4a", "ogg", "aac"
}
# ----------------------------------------


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def convert_to_wav_16k(input_path):
    """
    Convert any audio format to WAV 16kHz mono
    """
    audio, sr = librosa.load(input_path, sr=SR, mono=True)

    name = os.path.splitext(os.path.basename(input_path))[0]
    out_path = f"uploads/converted/{name}_16k.wav"

    os.makedirs("uploads/converted", exist_ok=True)
    sf.write(out_path, audio, SR)

    return out_path


def load_audio(path, *, fixed_length=True, max_duration_seconds=None):
    """
    Load audio at 16kHz mono and normalize it.

    Set fixed_length=False to preserve the entire recording for chunked
    inference. A duration limit is checked from file metadata before decoding.
    """
    if max_duration_seconds is not None:
        duration = librosa.get_duration(path=path)
        if (
            not np.isfinite(duration)
            or duration <= 0
            or duration > max_duration_seconds
        ):
            raise ValueError(
                f"Audio must be {max_duration_seconds:g} seconds or shorter."
            )

    audio, _ = librosa.load(path, sr=SR, mono=True)
    if audio.size == 0:
        raise ValueError("Audio file contains no samples.")

    audio = audio / (np.max(np.abs(audio)) + 1e-9)

    if fixed_length:
        if len(audio) < MAX_LEN:
            audio = np.pad(audio, (0, MAX_LEN - len(audio)))
        else:
            audio = audio[:MAX_LEN]

    return audio.astype(np.float32)
