import cv2
import time
import joblib
import torch
import numpy as np
from ultralytics import YOLO
from collections import defaultdict, deque
import torch.nn as nn


# ======================================================
#                1. CNN 模型定义
# ======================================================
class FallCNN(nn.Module):
    def __init__(self, num_classes=2):
        super(FallCNN, self).__init__()

        self.conv = nn.Sequential(
            nn.Conv1d(3, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.MaxPool1d(2),

            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.MaxPool1d(2),

            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(256),
        )

        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        # 输入要求：(B, 3, 50)
        x = self.conv(x)
        x = self.gap(x).squeeze(-1)
        x = self.fc(x)
        return x


# ======================================================
#                2. GPU 配置
# ======================================================
def setup_gpu():
    if torch.cuda.is_available():
        print(f"找到 GPU: {torch.cuda.get_device_name(0)}")
        return torch.device("cuda")
    else:
        print("未找到 GPU，使用 CPU")
        return torch.device("cpu")


# ======================================================
#                3. 加载 CNN 模型
# ======================================================
def load_cnn_model(device):
    print("加载 PyTorch CNN 模型...")
    try:
        info = joblib.load("../cnn_pytorch_info.pkl")
        scaler = info["scaler"]
        label_encoder = info["label_encoder"]

        model = FallCNN(num_classes=len(label_encoder.classes_))
        model.load_state_dict(torch.load("../cnn_pytorch_model.pth", map_location=device))
        model.to(device)
        model.eval()

        print("模型加载成功！")
        return model, scaler, label_encoder
    except Exception as e:
        print("加载 CNN 失败:", e)
        return None, None, None


# ======================================================
#                4. 参数设置
# ======================================================
UP_IDX = list(range(0, 11))
DOWN_IDX = [11, 12, 13, 14, 15, 16]
NOSE_IDX = 0

NO_PERSON_THRESHOLD = 5
MIN_BOX_RATIO = 0.02
MAX_MISSING_FRAMES = 3


# ======================================================
#                5. 辅助函数
# ======================================================
def check_keypoints_completeness(kps):
    if kps is None or len(kps) == 0:
        return False
    kps = kps[0]
    essential = [NOSE_IDX] + UP_IDX[:3] + DOWN_IDX[:3]
    return not any(np.allclose(kps[i], 0, atol=1e-3) for i in essential)


def check_box_size(box, frame_shape, min_ratio=MIN_BOX_RATIO):
    x1, y1, x2, y2 = box
    area = (x2 - x1) * (y2 - y1)
    return area / (frame_shape[0] * frame_shape[1]) >= min_ratio


# ======================================================
#                6. 特征提取：最近50帧 → (50, 3)
# ======================================================
def extract_features_50frames(kp_list, boxes_list):
    features = []
    for kps, box in zip(kp_list, boxes_list):
        kps = kps[0]
        x1, y1, x2, y2 = box
        h = max(y2 - y1, 1)

        nose_y = kps[NOSE_IDX][1]

        valid_up_y = [kps[i][1] for i in UP_IDX if kps[i][0] > 0]
        up_y = np.mean(valid_up_y) if valid_up_y else nose_y

        valid_down_y = [kps[i][1] for i in DOWN_IDX if kps[i][0] > 0]
        down_y = np.mean(valid_down_y) if valid_down_y else (y1 + h * 0.5)

        features.append([
            (nose_y - y1) / h,
            (down_y - y1) / h,
            (up_y - y1) / h
        ])

    while len(features) < 50:
        features.append(features[-1] if features else [0.5, 0.5, 0.5])

    return np.array(features[:50])


# ======================================================
#                7. CNN 预测
# ======================================================
def predict_cnn(model, scaler, le, feats, device):
    feats_flat = feats.reshape(-1, 3)
    feats_scaled = scaler.transform(feats_flat).reshape(50, 3)

    x = torch.tensor(feats_scaled, dtype=torch.float32).unsqueeze(0).to(device)
    x = x.permute(0, 2, 1)  # (1, 3, 50)

    with torch.no_grad():
        logits = model(x)
        prob = torch.softmax(logits, dim=1)[0]
    idx = torch.argmax(prob).item()
    conf = prob[idx].item()
    cls = le.inverse_transform([idx])[0]

    return cls, conf


# ======================================================
#                8. 清空缓存
# ======================================================
def reset_all_tracking_data(track_dict, box_dict, last_kp_dict, last_box_dict, missing_count_dict):
    print("连续 5 帧无人 → 清空所有缓存")
    for d in [track_dict, box_dict, last_kp_dict, last_box_dict, missing_count_dict]:
        d.clear()


# ======================================================
#                9. 主程序（含视频保存）
# ======================================================
if __name__ == "__main__":
    device = setup_gpu()
    cnn_model, scaler, le = load_cnn_model(device)
    if cnn_model is None:
        exit()

    pose_model = YOLO("../yolo11m-pose.pt")
    pose_model.to(device)

    cap = cv2.VideoCapture(r"C:\Users\StarCp\OneDrive\Desktop\ok.mp4")

    # ================================
    #   新增：初始化视频保存器
    # ================================
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    fps = cap.get(cv2.CAP_PROP_FPS)
    out = cv2.VideoWriter(
        "../output_fall_detected.mp4",
        fourcc,
        fps,
        (int(cap.get(3)), int(cap.get(4)))
    )

    track_dict = defaultdict(deque)
    box_dict = defaultdict(deque)
    last_kp_dict = {}
    last_box_dict = {}
    missing_count_dict = defaultdict(int)

    no_person_frames = 0
    frame_count = 0
    start_time = time.time()

    print("\n摔倒检测已启动！每帧使用最近50帧进行实时预测（滑动窗口）\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        H, W = frame.shape[:2]

        results = pose_model.track(frame, persist=True, device=device, verbose=False)

        detect_person = False
        if results and results[0].boxes is not None and results[0].boxes.id is not None:
            detect_person = True
            no_person_frames = 0

            ids = results[0].boxes.id.cpu().numpy().astype(int)
            boxes = results[0].boxes.xyxy.cpu().numpy()
            kps_all = results[0].keypoints.xy.cpu().numpy()

            for tid, box, kps in zip(ids, boxes, kps_all):
                kps = kps[None, :, :]

                if not check_box_size(box, (H, W)):
                    continue

                ok = check_keypoints_completeness(kps)

                if ok:
                    missing_count_dict[tid] = 0
                    track_dict[tid].append(kps)
                    box_dict[tid].append(box)
                    last_kp_dict[tid] = kps
                    last_box_dict[tid] = box
                else:
                    missing_count_dict[tid] += 1
                    if tid in last_kp_dict and missing_count_dict[tid] <= MAX_MISSING_FRAMES:
                        track_dict[tid].append(last_kp_dict[tid])
                        box_dict[tid].append(last_box_dict[tid])
                    else:
                        continue

                # 每帧预测
                if len(track_dict[tid]) >= 50:
                    recent_kps = list(track_dict[tid])[-50:]
                    recent_boxes = list(box_dict[tid])[-50:]

                    feats = extract_features_50frames(recent_kps, recent_boxes)
                    cls, conf = predict_cnn(cnn_model, scaler, le, feats, device)

                    label = f"{cls.upper()} {conf:.3f}"
                    color = (0, 0, 255) if cls == "fall" else (0, 255, 0)
                else:
                    label = f"Collecting {len(track_dict[tid])}/50"
                    color = (255, 255, 0)

                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        if not detect_person:
            no_person_frames += 1
            if no_person_frames >= NO_PERSON_THRESHOLD:
                reset_all_tracking_data(track_dict, box_dict, last_kp_dict, last_box_dict, missing_count_dict)
                no_person_frames = 0

        # ================================
        #      新增：写入输出视频帧
        # ================================
        out.write(frame)

        cv2.imshow("Fall Detection ", frame)
        if cv2.waitKey(1) == 27:
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()

    print(f"\n检测结束，平均 FPS: {frame_count / (time.time() - start_time):.2f}")
