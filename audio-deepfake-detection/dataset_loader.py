import os
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
import numpy as np

from audio_utils import load_audio
from feature_extraction import extract_logmel

class ASVSpoofDataset(Dataset):
    def __init__(self, audio_dir, protocol_path, train=True):
        self.audio_dir = audio_dir
        self.ast_dir = os.path.join(os.path.dirname(audio_dir), "ast_embeddings")
        self.train = train

        self.samples = []
        with open(protocol_path) as f:
            for line in f:
                p = line.strip().split()
                audio_id = p[1]
                label = 0 if p[-1] == "bonafide" else 1
                self.samples.append((audio_id, label))

    def augment(self, audio):
        if np.random.rand() < 0.3:
            noise = np.random.randn(len(audio)) * 0.005
            audio = audio + noise
        return audio

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        audio_id, label = self.samples[idx]

        wav_path = os.path.join(self.audio_dir, audio_id + ".flac")
        ast_path = os.path.join(self.ast_dir, audio_id + ".pt")

        audio = load_audio(wav_path)

        if self.train:
            audio = self.augment(audio)

        mel = extract_logmel(audio)
        ast = torch.load(ast_path, map_location="cpu").squeeze(0)
        ast = F.normalize(ast, dim=0)

        return (
            torch.tensor(mel, dtype=torch.float32),
            ast.float(),
            torch.tensor(label, dtype=torch.float32)
        )
