import os
from flask import Flask, request, render_template
from werkzeug.utils import secure_filename
from infer_fusion import predict_on_video

UPLOAD_FOLDER = "uploads"
TMP_FOLDER = os.path.join(UPLOAD_FOLDER, "tmp")
MODEL_PATH = "fusion_model.h5"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(TMP_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        file = request.files.get("file")
        if file and file.filename:
            filename = secure_filename(file.filename)
            save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(save_path)

            try:
                result = predict_on_video(
                    save_path, model_path=MODEL_PATH, tmp_dir=TMP_FOLDER, fps=1
                )
            except Exception as e:
                result = f"❌ Error: {e}"

    return render_template("index.html", result=result)


if __name__ == "__main__":
    app.run(port=5002, debug=True)
