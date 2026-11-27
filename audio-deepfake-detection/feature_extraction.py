import librosa
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoProcessor, AutoModel

# --------------------------------------------------
# Audio / Spectrogram parameters
# --------------------------------------------------
SR = 16000
N_MELS = 128
N_FFT = 512
HOP = 320
FIXED_T = 201

# --------------------------------------------------
# Load AST model ONCE
# --------------------------------------------------
processor = AutoProcessor.from_pretrained(
    "MIT/ast-finetuned-audioset-10-10-0.4593"
)
ast_model = AutoModel.from_pretrained(
    "MIT/ast-finetuned-audioset-10-10-0.4593"
)
ast_model.eval()


# --------------------------------------------------
# Log-Mel feature extraction (CNN input)
# --------------------------------------------------
def extract_logmel(audio: np.ndarray) -> np.ndarray:
    """
    Returns:
        log-mel spectrogram of shape (1, 128, 201)
    """

    # 1. Mel spectrogram
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=SR,
        n_fft=N_FFT,
        hop_length=HOP,
        n_mels=N_MELS
    )

    # 2. Convert to log scale
    logmel = librosa.power_to_db(mel, ref=np.max)

    # 3. Fix time dimension
    if logmel.shape[1] < FIXED_T:
        logmel = np.pad(
            logmel,
            ((0, 0), (0, FIXED_T - logmel.shape[1])),
            mode="constant"
        )
    else:
        logmel = logmel[:, :FIXED_T]

    # --------------------------------------------------
    # ✅ LOG-MEL NORMALIZATION (CRITICAL)
    # --------------------------------------------------
    mean = logmel.mean()
    std = logmel.std() + 1e-9
    logmel = (logmel - mean) / std

    # CNN expects (channels, freq, time)
    return logmel[np.newaxis, :, :].astype(np.float32)


# --------------------------------------------------
# AST feature extraction (Transformer input)
# --------------------------------------------------
def extract_ast(audio: np.ndarray) -> torch.Tensor:
    """
    Returns:
        AST embedding of shape (1, 768)
    """

    inputs = processor(
        audio,
        sampling_rate=SR,
        return_tensors="pt",
        padding=True
    )

    with torch.no_grad():
        outputs = ast_model(**inputs)

    # Mean pooling
    emb = outputs.last_hidden_state.mean(dim=1)

    # Normalize AST embedding
    return F.normalize(emb, dim=1).float()
