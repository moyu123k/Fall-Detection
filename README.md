# Fall Detection

基于人体姿态估计 (YOLO-Pose) 的摔倒检测系统。

## Overview

本项目使用 YOLO-Pose 从视频中提取 17 个 COCO 人体关键点，训练 CNN / LSTM / SVM 分类器，基于关键点时间序列区分"摔倒"和"站立"动作。

**Pipeline:** Video → Keypoint Extraction → Feature Engineering → Model Training → Real-time Prediction

## Project Structure

```
Project26/
├── core/                       # Core scripts (training / data / prediction)
│   ├── train_*.py              # Model training scripts
│   ├── extract_*.py            # Keypoint extraction scripts
│   └── predict_*.py            # Inference / real-time prediction
├── video/                      # Source training videos
├── video_data_FULL/            # Extracted keypoint data (txt)
├── nose_keypoints/             # Nose keypoint features
├── under_keypoints/            # Lower body keypoint features
├── up_keypoints/               # Upper body keypoint features
├── new_fangfa/                 # Improved angle-based method
├── output/                     # Output results & figures
└── *.h5 *.pth *.pkl            # Trained model files
```

## Models

| Model | Framework | Input Shape | Description |
|-------|-----------|-------------|-------------|
| CNN (1D Conv) | PyTorch / TensorFlow | (50, 3) | 3 features × 50 frames |
| LSTM | TensorFlow | (50, 3) | Sequential modeling |
| SVM (RBF) | scikit-learn | (150,) | Flattened feature vector |

## Quick Start

```bash
# 1. Extract keypoints from videos
cd core
python extract_keypoints_batch.py

# 2. Extract features
python extract_keypoints_runner.py

# 3. Train a model
python train_lstm.py

# 4. Run real-time detection
python predict_lstm_realtime.py
```

## Requirements

- Python 3.8+
- PyTorch / TensorFlow
- Ultralytics YOLO
- OpenCV
- scikit-learn
- joblib

## License

MIT
