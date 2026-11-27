import os
from PIL import Image

def clean_dataset(base_dir):
    removed = 0
    for root, _, files in os.walk(base_dir):
        for f in files:
            file_path = os.path.join(root, f)
            try:
                # keep only jpg/jpeg/png
                if not (f.lower().endswith(".jpg") or f.lower().endswith(".jpeg") or f.lower().endswith(".png")):
                    os.remove(file_path)
                    removed += 1
                    continue

                # check if image can be opened
                with Image.open(file_path) as img:
                    img.verify()
            except Exception:
                os.remove(file_path)
                removed += 1
    print(f"[INFO] Cleanup done. Removed {removed} bad files.")

# Run cleanup
clean_dataset("processed_faces/train/real")
clean_dataset("processed_faces/train/fake")   # if you have val folder
