# Architectural Diagram for Deepfake Detection Project

## High-Level Architecture

```
┌─────────────────┐
│     User        │
└─────────┬───────┘
          │
          ▼
┌──────────────────────────────────────┐
│ Django project (Port 8000)           │
│ /             Home dashboard         │
│ /audio/       Audio detector          │
│ /video/       Video detector          │
└──────────────────┬───────────────────┘
                   │
           ┌───────┴────────┐
           ▼                ▼
┌───────────────────┐ ┌───────────────────┐
│ PyTorch audio ML  │ │ TensorFlow video ML│
│ Existing weights  │ │ Existing weights   │
└───────────────────┘ └───────────────────┘
```

## Detailed Data Flow

### Audio Detection Service
```
Upload Audio File
       │
       ▼
   Load & Preprocess
   (16kHz, mono, 4s chunks)
       │
       ▼
   Extract Features
   ├── Log-Mel Spectrogram (CNN)
   └── AST Embeddings (Transformer)
       │
       ▼
   CNN-AST Fusion Model
   (PyTorch, Focal Loss)
       │
       ▼
   Aggregate Predictions
   (70% max + 30% mean)
       │
       ▼
   Threshold Comparison
   (Calibrated on fake scores)
       │
       ▼
   Result: REAL/FAKE/UNCERTAIN
```

### Video Detection Service
```
Upload Video File
       │
       ▼
   Extract Frames
   (1 FPS, 112x112 RGB)
       │
       ▼
   ViT Model Prediction
   (Keras, Fusion Model)
       │
       ▼
   Average Predictions
       │
       ▼
   Result: REAL/FAKE
```

## Training Pipeline (Audio)
```
ASVspoof2019_LA Dataset
       │
       ▼
   Precompute AST Embeddings
   (for train/dev/eval sets)
       │
       ▼
   Train CNN-AST Model
   ├── Focal Loss
   ├── Balanced Sampling
   ├── Gradient Clipping
   └── Threshold Calibration
       │
       ▼
   Saved Models & Thresholds
   (model/cnn_ast_final.pth)
```

## Shared Components
- **Static Assets**: CSS/JS in `static/`
- **Templates**: HTML in `templates/`
- **Uploads**: Per-app upload directories
- **Models**: Pre-trained weights and thresholds

## Technology Stack
- **Web Framework**: Django (Python)
- **Audio ML**: PyTorch, Librosa, Transformers (AST)
- **Video ML**: Keras, TensorFlow, OpenCV, vit_keras
- **Data**: ASVspoof2019_LA (FLAC audio, protocols)