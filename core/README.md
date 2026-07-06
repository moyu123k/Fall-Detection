# Core Scripts - Fall Detection Core Code

## File Categories

### Training
| File | Description | Framework |
|------|-------------|-----------|
| `train_lstm.py` | LSTM / CNN / SVM training (selectable) | TensorFlow + sklearn |
| `train_cnn.py` | CNN + SVM training | PyTorch + sklearn |
| `train_svm.py` | SVM training (with class weights) | sklearn |
| `train_cnn_tensorboard.py` | CNN training (TensorBoard integrated) | PyTorch |

### Data Acquisition
| File | Description |
|------|-------------|
| `extract_keypoints.py` | Core: YOLO pose tracking + keypoint extraction → `video_data_FULL/` |
| `extract_keypoints_batch.py` | Batch video processing + data validation |
| `extract_all_keypoints.py` | All keypoints extraction (legacy) |
| `extract_nose_keypoints.py` | Extract nose keypoints → `nose_keypoints/` |
| `extract_lower_keypoints.py` | Extract lower body keypoints → `under_keypoints/` |
| `extract_upper_keypoints.py` | Extract upper body keypoints → `up_keypoints/` |
| `extract_keypoints_runner.py` | One-click: run all three keypoint extractions |

### Prediction
| File | Description | Model |
|------|-------------|-------|
| `predict_cnn_offline.py` | Offline batch prediction (full video → predict) | CNN (Keras) |
| `predict_svm_offline.py` | Offline batch prediction (full video → predict) | SVM |
| `predict_lstm_realtime.py` | Real-time video stream prediction (sliding window) | LSTM |
| `predict_svm_realtime.py` | Real-time video stream prediction (sliding window) | SVM |
| `predict_cnn_realtime.py` | Real-time prediction + output video saved | CNN (PyTorch) |
| `predict_cnn_loader.py` | CNN model loader & prediction helper module | CNN (Keras) |

## Usage

Run scripts from the `core/` directory. They use `../` relative paths to access model files and data folders in the parent directory.

```bash
# Training
cd core
python train_lstm.py              # Choose LSTM / CNN / SVM
python train_cnn.py               # CNN or SVM
python train_cnn_tensorboard.py   # CNN (with TensorBoard)

# Data extraction
python extract_keypoints.py       # Single video → keypoint data
python extract_keypoints_batch.py # Batch process video/ directory
python extract_keypoints_runner.py # Extract all 3 keypoint types

# Prediction
python predict_lstm_realtime.py   # LSTM real-time detection
python predict_svm_realtime.py    # SVM real-time detection
python predict_cnn_realtime.py    # CNN real-time detection + output video
```

## Notes

- Model files (`.h5`, `.pth`, `.pkl`) and data folders remain in the project root
- Scripts access parent-directory resources via `../` prefix
- `new_fangfa/` contains the improved angle-based feature method
