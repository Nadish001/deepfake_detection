import os
import torch
import numpy as np
from flask import Flask, request, render_template, redirect, flash, send_from_directory
from werkzeug.utils import secure_filename

from audio_utils import load_audio
from feature_extraction import extract_logmel, extract_ast
from model.cnn_ast_model import CNN_AST_Model

# ---------------- CONFIG ----------------
SR = 16000
CHUNK_SEC = 4
UPLOAD_FOLDER = "uploads"
MODEL_PATH = "model/cnn_ast_final.pth"
THRESHOLD = float(np.load("model/best_threshold.npy"))
ALLOWED_EXT = {"wav", "mp3", "flac", "ogg", "m4a"}

# ---------------- APP ----------------
app = Flask(__name__)
app.secret_key = "deepfake"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ---------------- DEVICE & MODEL ----------------
device = "cuda" if torch.cuda.is_available() else "cpu"

model = CNN_AST_Model().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

print("✅ Model loaded on", device)


# ---------------- UTILS ----------------
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


def split_audio(audio):
    L = SR * CHUNK_SEC
    if len(audio) < L:
        return [audio]  # handle short audio safely
    return [audio[i:i + L] for i in range(0, len(audio) - L + 1, L)]


# ---------------- ROUTES ----------------
@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


@app.route("/", methods=["GET", "POST"])
def index():
    result = score = filename = None

    if request.method == "POST":

        if "file" not in request.files:
            flash("No file uploaded")
            return redirect(request.url)

        file = request.files["file"]

        if file.filename == "":
            flash("No file selected")
            return redirect(request.url)

        if not allowed_file(file.filename):
            flash("Unsupported audio format")
            return redirect(request.url)

        filename = secure_filename(file.filename)
        path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(path)

        # ---------------- LOAD AUDIO ----------------
        audio = load_audio(path)
        chunks = split_audio(audio)

        seg_scores = []
        ast_feats = []

        with torch.no_grad():
            for c in chunks:
                mel = extract_logmel(c)
                mel = torch.tensor(mel, dtype=torch.float32).unsqueeze(0).to(device)
                # shape: (1, 1, 128, 201)

                ast = extract_ast(c).to(device)
                ast_feats.append(ast)

                logit = model(mel, ast)
                prob = torch.sigmoid(logit).item()
                seg_scores.append(prob)

        # ---------------- AGGREGATION ----------------
        ast_smooth = torch.mean(torch.stack(ast_feats), dim=0)

        # Hybrid aggregation (robust)
        score = 0.7 * max(seg_scores) + 0.3 * np.mean(seg_scores)

        # Confidence margin
        if 0.48 < score < 0.52:
            result = "UNCERTAIN"
        else:
            result = "FAKE" if score > THRESHOLD else "REAL"

    return render_template(
        "index.html",
        result=result,
        score=score,
        filename=filename
    )


# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(port=5001, debug=True)
