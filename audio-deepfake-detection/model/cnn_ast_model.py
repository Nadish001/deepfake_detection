import torch
import torch.nn as nn
import torch.nn.functional as F

class CNNExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.fc = nn.Linear(128, 256)

    def forward(self, x):
        x = self.net(x).view(x.size(0), -1)
        return F.normalize(self.fc(x), dim=1)


class CNN_AST_Model(nn.Module):
    def __init__(self, temperature=1.5):
        super().__init__()
        self.temperature = temperature
        self.cnn = CNNExtractor()

        self.cls = nn.Sequential(
            nn.Linear(256 + 768, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 1)
        )

    def forward(self, mel, ast):
        cnn_feat = self.cnn(mel)
        fused = torch.cat([cnn_feat, ast], dim=1)
        return self.cls(fused).squeeze(1) / self.temperature
