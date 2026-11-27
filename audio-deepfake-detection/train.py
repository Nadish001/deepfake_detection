import os
import warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import accuracy_score

from dataset_loader import ASVSpoofDataset
from model.cnn_ast_model import CNN_AST_Model


# --------------------------------------------------
# Focal Loss (handles imbalance)
# --------------------------------------------------
class FocalLoss(torch.nn.Module):
    def __init__(self, gamma=2):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"
        )
        pt = torch.exp(-bce)
        return ((1 - pt) ** self.gamma * bce).mean()


# --------------------------------------------------
# MAIN
# --------------------------------------------------
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    # ---------------- DATASETS ----------------
    train_dataset = ASVSpoofDataset(
        audio_dir="LA/ASVspoof2019_LA_train/flac",
        protocol_path="LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt",
        train=True
    )

    val_dataset = ASVSpoofDataset(
        audio_dir="LA/ASVspoof2019_LA_dev/flac",
        protocol_path="LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt",
        train=False
    )

    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")

    # ---------------- BALANCED SAMPLER ----------------
    labels = [y for _, y in train_dataset.samples]
    class_count = np.bincount(labels)
    weights = [1.0 / class_count[y] for y in labels]
    sampler = WeightedRandomSampler(weights, len(weights), replacement=True)

    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        sampler=sampler,
        num_workers=2,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )

    # ---------------- MODEL ----------------
    model = CNN_AST_Model().to(device)
    criterion = FocalLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    # ---------------- TRAINING ----------------
    EPOCHS = 10

    train_loss_hist, val_loss_hist = [], []
    train_acc_hist, val_acc_hist = [], []

    THRESHOLD_LIST = []

    for epoch in range(EPOCHS):
        # -------- TRAIN --------
        model.train()
        running_loss = 0
        preds, labels_epoch = [], []

        for mel, ast, y in train_loader:
            mel, ast, y = mel.to(device), ast.to(device), y.to(device)

            logits = model(mel, ast)
            loss = criterion(logits, y)

            optimizer.zero_grad()
            loss.backward()

            # ✅ GRADIENT CLIPPING
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)

            optimizer.step()

            running_loss += loss.item()
            prob = torch.sigmoid(logits)
            preds.extend((prob > 0.5).cpu().numpy())
            labels_epoch.extend(y.cpu().numpy())

        train_loss = running_loss / len(train_loader)
        train_acc = accuracy_score(labels_epoch, preds)

        # -------- VALIDATION --------
        model.eval()
        running_loss = 0
        val_scores, val_labels = [], []
        val_preds = []

        with torch.no_grad():
            for mel, ast, y in val_loader:
                mel, ast, y = mel.to(device), ast.to(device), y.to(device)

                logits = model(mel, ast)
                loss = criterion(logits, y)

                running_loss += loss.item()
                prob = torch.sigmoid(logits)

                val_scores.extend(prob.cpu().numpy())
                val_labels.extend(y.cpu().numpy())
                val_preds.extend((prob > 0.5).cpu().numpy())

        val_loss = running_loss / len(val_loader)
        val_acc = accuracy_score(val_labels, val_preds)

        # ✅ THRESHOLD CALIBRATION (IMPORTANT)
        fake_scores = [s for s, l in zip(val_scores, val_labels) if l == 1]
        best_threshold = float(np.mean(fake_scores) * 0.7)
        THRESHOLD_LIST.append(best_threshold)

        train_loss_hist.append(train_loss)
        val_loss_hist.append(val_loss)
        train_acc_hist.append(train_acc)
        val_acc_hist.append(val_acc)

        print(
            f"Epoch {epoch+1}/{EPOCHS} | "
            f"Train Acc: {train_acc:.4f} | "
            f"Val Acc: {val_acc:.4f} | "
            f"Threshold: {best_threshold:.3f}"
        )

    # ---------------- SAVE MODEL & THRESHOLD ----------------
    os.makedirs("model", exist_ok=True)
    torch.save(model.state_dict(), "model/cnn_ast_final.pth")

    final_threshold = float(np.mean(THRESHOLD_LIST))
    np.save("model/best_threshold.npy", final_threshold)

    print("✅ Model saved: model/cnn_ast_final.pth")
    print(f"✅ Threshold saved: {final_threshold:.3f}")

    # ---------------- SAVE PLOTS ----------------
    os.makedirs("plots", exist_ok=True)
    epochs = range(1, EPOCHS + 1)

    plt.figure()
    plt.plot(epochs, train_loss_hist, label="Train Loss")
    plt.plot(epochs, val_loss_hist, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig("plots/loss_curve.png", dpi=300)
    plt.close()

    plt.figure()
    plt.plot(epochs, train_acc_hist, label="Train Accuracy")
    plt.plot(epochs, val_acc_hist, label="Val Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    plt.savefig("plots/accuracy_curve.png", dpi=300)
    plt.close()

    print("✅ Training complete, plots saved in /plots")


# --------------------------------------------------
# ENTRY POINT (Windows safe)
# --------------------------------------------------
if __name__ == "__main__":
    main()
