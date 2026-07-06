import cv2
import numpy as np
from ultralytics import YOLO
import joblib
from collections import defaultdict, deque
import time

# ==========================
# 关键点索引
# ==========================
UP_IDX = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]  # 上半身
DOWN_IDX = [11, 12, 13, 14, 15, 16]  # 下半身
NOSE_IDX = 0

# ==========================
# 配置参数
# ==========================
NO_PERSON_THRESHOLD = 5  # 连续5帧无人就重置
INCOMPLETE_KP_THRESHOLD = 5  # 连续5帧关键点不全就不检测
MIN_BOX_RATIO = 0.02  # 目标框面积与图片面积的最小比值（2%）

# ==========================
# 加载SVM模型
# ==========================
def load_svm_model():
    print("加载SVM模型...")
    try:
        model_info = joblib.load("../svm_model.pkl")
        model = model_info["model"]        # SVM 模型
        scaler = model_info["scaler"]      # 特征归一化
        label_encoder = model_info["label_encoder"]
        print(f"SVM 模型类别: {label_encoder.classes_}")
        return model, scaler, label_encoder
    except Exception as e:
        print(f"加载失败: {e}")
        return None, None, None

# ==========================
# 特征提取
# ==========================
def check_keypoints_completeness(kps):
    if kps is None or len(kps) == 0:
        return False
    kps = kps[0]
    essential_indices = [NOSE_IDX] + UP_IDX[:3] + DOWN_IDX[:3]
    for idx in essential_indices:
        if idx < len(kps):
            if np.allclose(kps[idx], 0, atol=1e-3):
                return False
    return True

def check_box_size(box, frame_shape, min_ratio=MIN_BOX_RATIO):
    if box is None or len(box) < 4:
        return False
    x1, y1, x2, y2 = box
    box_area = (x2 - x1) * (y2 - y1)
    frame_area = frame_shape[0] * frame_shape[1]
    return (box_area / frame_area) >= min_ratio

def extract_features_50frames(kp_list, boxes_list):
    features_50 = []
    for kps, box in zip(kp_list, boxes_list):
        kps = kps[0]
        x1, y1, x2, y2 = box
        h_box = max(y2 - y1, 1)
        nose_y = kps[NOSE_IDX][1]
        up_y = np.mean(kps[UP_IDX], axis=0)[1]
        down_y = np.mean(kps[DOWN_IDX], axis=0)[1]
        nose_rel_y = (nose_y - y1) / h_box
        up_rel_y = (up_y - y1) / h_box
        down_rel_y = (down_y - y1) / h_box
        features_50.append([nose_rel_y, down_rel_y, up_rel_y])
    while len(features_50) < 50:
        features_50.append(features_50[-1] if features_50 else [0.5, 0.5, 0.5])
    return np.array(features_50[:50]).flatten()  # SVM 输入一维向量

# ==========================
# SVM预测
# ==========================
def predict_svm(model, scaler, le, features_50):
    features_scaled = scaler.transform(features_50.reshape(1, -1))
    idx = model.predict(features_scaled)[0]
    cls = le.inverse_transform([idx])[0]
    prob = None
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(features_scaled)[0][idx]
    return cls, prob

def reset_all_tracking_data(track_dict, box_dict, last_kp_dict, last_box_dict, track_history, incomplete_kp_count):
    track_dict.clear()
    box_dict.clear()
    last_kp_dict.clear()
    last_box_dict.clear()
    track_history.clear()
    incomplete_kp_count.clear()

# ==========================
# 主推理
# ==========================
if __name__ == "__main__":
    svm_model, svm_scaler, svm_le = load_svm_model()
    if svm_model is None:
        exit(1)

    pose_model = YOLO("../yolo11m-pose.pt")
    cap = cv2.VideoCapture(r"C:\Users\StarCp\OneDrive\Desktop\cam8.avi")

    track_dict = defaultdict(lambda: deque(maxlen=50))
    box_dict = defaultdict(lambda: deque(maxlen=50))
    last_kp_dict = {}
    last_box_dict = {}
    track_history = {}
    incomplete_kp_count = defaultdict(int)
    no_person_frames = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_height, frame_width = frame.shape[:2]

        results = pose_model.track(frame, persist=True, verbose=False)
        current_ids = set()

        if results:
            result = results[0]
            if result.boxes is not None and result.boxes.id is not None:
                track_ids = result.boxes.id.cpu().numpy().astype(int)
                boxes = result.boxes.xyxy.cpu().numpy()
                kps_all = result.keypoints.xy.cpu().numpy()
                no_person_frames = 0

                for tid, box, kps in zip(track_ids, boxes, kps_all):
                    current_ids.add(tid)
                    kps = np.expand_dims(kps, axis=0)
                    if not check_box_size(box, (frame_height, frame_width)):
                        continue
                    kp_complete = check_keypoints_completeness(kps)
                    if kp_complete:
                        incomplete_kp_count[tid] = 0
                        track_dict[tid].append(kps)
                        box_dict[tid].append(box)
                        last_kp_dict[tid] = kps
                        last_box_dict[tid] = box
                    else:
                        incomplete_kp_count[tid] += 1
                        if tid in last_kp_dict:
                            track_dict[tid].append(last_kp_dict[tid])
                            box_dict[tid].append(last_box_dict[tid])
                        else:
                            continue

                    if tid not in track_history:
                        track_history[tid] = {'last_prediction': 'stand', 'count': 0}

                    label = "STAND"
                    color = (0, 255, 0)
                    confidence = 0.0

                    if incomplete_kp_count[tid] >= INCOMPLETE_KP_THRESHOLD:
                        label = "INCOMPLETE KP"
                        color = (255, 165, 0)
                    elif len(track_dict[tid]) >= 50 and incomplete_kp_count[tid] == 0:
                        features_50 = extract_features_50frames(list(track_dict[tid]), list(box_dict[tid]))
                        cls, confidence = predict_svm(svm_model, svm_scaler, svm_le, features_50)

                        # 状态平滑
                        if cls == "fall":
                            track_history[tid]['count'] += 1
                            if track_history[tid]['count'] >= 3:
                                track_history[tid]['last_prediction'] = "fall"
                        else:
                            track_history[tid]['count'] = max(0, track_history[tid]['count'] - 1)
                            if track_history[tid]['count'] == 0:
                                track_history[tid]['last_prediction'] = "stand"

                        if track_history[tid]['last_prediction'] == "fall":
                            label = f"FALL"
                            color = (0, 0, 255)
                        else:
                            label = f"STAND"
                            color = (0, 255, 0)

                    x1, y1, x2, y2 = box.astype(int)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, label, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

                # 对丢失目标使用最后关键点填充
                for tid in list(track_dict.keys()):
                    if tid not in current_ids and tid in last_kp_dict and tid in last_box_dict:
                        if (check_keypoints_completeness(last_kp_dict[tid]) and
                                check_box_size(last_box_dict[tid], (frame_height, frame_width))):
                            track_dict[tid].append(last_kp_dict[tid])
                            box_dict[tid].append(last_box_dict[tid])
                        else:
                            incomplete_kp_count[tid] += 1
            else:
                no_person_frames += 1
        else:
            no_person_frames += 1

        if no_person_frames >= NO_PERSON_THRESHOLD:
            reset_all_tracking_data(track_dict, box_dict, last_kp_dict, last_box_dict, track_history,
                                    incomplete_kp_count)
            no_person_frames = 0

        cv2.imshow("Fall Detection", frame)
        if cv2.waitKey(1) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
    print("处理完成")
