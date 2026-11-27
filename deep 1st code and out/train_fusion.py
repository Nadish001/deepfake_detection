# train_fusion_vit.py
import os
import pathlib
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from keras.layers import Dense, Dropout, GlobalAveragePooling2D, Input, Concatenate, Flatten, BatchNormalization
from keras.models import Model
from vit_keras import vit

# ================= CONFIG =================
DATA_DIR = "/kaggle/input/processed/processed_faces/train"  # contains 'real' and 'fake'
BATCH_SIZE = 32
IMG_SIZE = (160, 160)
EPOCHS = 15
MODEL_SAVE_PATH = "fusion_model.h5"
PLOT_SAVE_PATH = "training_curves_vit.png"
# ==========================================

# ================= MIXED PRECISION =================
from keras import mixed_precision
mixed_precision.set_global_policy("mixed_float16")

# ================= GPU CHECK =================
if len(tf.config.list_physical_devices('GPU')) > 0:
    print("✅ GPU available")
else:
    print("❌ Using CPU")

# ================= DATA PIPELINE =================
# List images per class
real_files = list(pathlib.Path(DATA_DIR + "/real").glob("*.jpg"))
fake_files = list(pathlib.Path(DATA_DIR + "/fake").glob("*.jpg"))

# Shuffle files
np.random.seed(42)
np.random.shuffle(real_files)
np.random.shuffle(fake_files)

# Split 80/20
split_real = int(0.8 * len(real_files))
split_fake = int(0.8 * len(fake_files))

train_files = real_files[:split_real] + fake_files[:split_fake]
val_files = real_files[split_real:] + fake_files[split_fake:]

# Shuffle final train/val sets
np.random.shuffle(train_files)
np.random.shuffle(val_files)

print(f"✅ Train samples: {len(train_files)}, Validation samples: {len(val_files)}")

# ================= DATA AUGMENTATION =================
data_augmentation = keras.Sequential([
    keras.layers.RandomFlip("horizontal"),
    keras.layers.RandomRotation(0.05),
    keras.layers.RandomZoom(0.05),
])

# Preprocessing function
def preprocess(path, label, augment=False):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, IMG_SIZE)
    img = img / 255.0
    if augment:
        img = data_augmentation(img)
    return img, label

def paths_to_dataset(files, augment=False):
    paths = [str(f) for f in files]
    labels = [0 if "real" in str(f) else 1 for f in files]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(lambda x, y: preprocess(x, y, augment), num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.shuffle(1000).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds

train_ds = paths_to_dataset(train_files, augment=True)
val_ds   = paths_to_dataset(val_files, augment=False)

# ================= MODEL =================
input_tensor = Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))

# ----- Xception branch -----
base_cnn = keras.applications.Xception(weights="imagenet", include_top=False, input_tensor=input_tensor)
x = GlobalAveragePooling2D()(base_cnn.output)
x = Dense(512, activation="relu")(x)
x = BatchNormalization()(x)
x = Dropout(0.5)(x)

# ----- ViT branch -----
base_vit = vit.vit_b16(
    image_size=IMG_SIZE[0],
    pretrained=True,
    include_top=False,
    pretrained_top=False
)
y = base_vit(input_tensor)
y = Flatten()(y)
y = Dense(512, activation="relu")(y)
y = BatchNormalization()(y)
y = Dropout(0.5)(y)

# ----- Fusion Head (simplified) -----
fusion = Concatenate()([x, y])

fusion = Dense(1024, activation="relu")(fusion)
fusion = BatchNormalization()(fusion)
fusion = Dropout(0.5)(fusion)

fusion = Dense(512, activation="relu")(fusion)
fusion = BatchNormalization()(fusion)
fusion = Dropout(0.3)(fusion)

fusion = Dense(256, activation="relu")(fusion)
fusion = BatchNormalization()(fusion)
fusion = Dropout(0.2)(fusion)

output = Dense(1, activation="sigmoid", dtype="float32")(fusion)

model = Model(inputs=input_tensor, outputs=output)

# Make all layers trainable
for layer in base_cnn.layers:
    layer.trainable = True
for layer in base_vit.layers:
    layer.trainable = True

# ================= COMPILE =================
optimizer = keras.optimizers.Adam(learning_rate=1e-4)

model.compile(
    optimizer=optimizer,
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ================= CALLBACKS =================
callbacks = [
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=3, verbose=1, min_lr=1e-6
    ),
    keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=7, restore_best_weights=True, verbose=1
    ),
    keras.callbacks.ModelCheckpoint(
        MODEL_SAVE_PATH, monitor="val_accuracy", save_best_only=True, verbose=1
    )
]

# ================= TRAIN =================
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

# ================= PLOT =================
plt.figure(figsize=(12, 5))

# Loss
plt.subplot(1, 2, 1)
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss")
plt.legend()

# Accuracy
plt.subplot(1, 2, 2)
plt.plot(history.history["accuracy"], label="Train Accuracy")
plt.plot(history.history["val_accuracy"], label="Val Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training vs Validation Accuracy")
plt.legend()

plt.tight_layout()
plt.savefig(PLOT_SAVE_PATH)
print(f"📊 Training curves saved at {PLOT_SAVE_PATH}")
plt.show()
