import os
import torch
from audio_utils import load_audio
from feature_extraction import extract_ast

BASE_DIR = "LA/ASVspoof2019_LA_dev"
FLAC_DIR = BASE_DIR + "/flac"
SAVE_DIR = BASE_DIR + "/ast_embeddings"

os.makedirs(SAVE_DIR, exist_ok=True)

for f in os.listdir(FLAC_DIR):
    if not f.endswith(".flac"):
        continue

    audio = load_audio(os.path.join(FLAC_DIR, f))
    emb = extract_ast(audio).cpu()
    torch.save(emb, os.path.join(SAVE_DIR, f.replace(".flac", ".pt")))
    print("Saved:", f)
