import cv2
import numpy as np
from ultralytics import YOLO
import joblib
import tensorflow as tf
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
NO_PERSON_THRESHOLD = 5
INCOMPLETE_KP_THRESHOLD = 5
MIN_BOX_RATIO = 0.02


# ==========================
# ❶ LSTM 模型加载
# ==========================
def load_lstm_model():
    print("加载 LSTM 模型...")

    try:
        model_info = joblib.load("../lstm_model_info.pkl")
        model = tf.keras.models.load_model("../lstm_model.h5")
        scaler = model_info["scaler"]
        label_encoder = model_info["label_encoder"]

        input_shape = model.input_shape[1:]   # (50, 3)

        print(f"模型输入: {input_shape}, 类别: {label_encoder.classes_}")

        return model, scaler, label_encoder, input_shape

    except Exception as e:
        print(f"加载失败: {e}")
        return None, None, None, None


# ==========================
# 关键点完整性检查
# ==========================
def check_keypoints_completeness(kps, confidence_threshold=0.5):
    if kps is None or len(kps) == 0:
        return False

    kps = kps[0]

    essential_indices = [NOSE_IDX] + UP_IDX[:3] + DOWN_IDX[:3]

    for idx in essential_indices:
        point = kps[idx]
        if np.allclose(point, 0, atol=1e-3):
            return False

    return True


# ==========================
# 目标框检查
# ==========================
def check_box_size(box, frame_shape, min_ratio=MIN_BOX_RATIO):
    if box is None or len(box) < 4:
        return False

    x1, y1, x2, y2 = box
    box_area = (x2 - x1) * (y2 - y1)
    frame_area = frame_shape[0] * frame_shape[1]

    return (box_area / frame_area) >= min_ratio


# ==========================
# 提取 50 帧特征 (3 个特征)
# ==========================
def extract_features_50frames(kp_list, boxes_list):
    features_50 = []

    for kps, box in zip(kp_list, boxes_list):
        kps = kps[0]
        x1, y1, x2, y2 = box
        h_box = max(y2 - y1, 1)

        nose_y = kps[NOSE_IDX][1]
        up_y = np.mean(kps[UP_IDX], axis=0)[1]
        down_y = np.mean(kps[DOWN_IDX], axis=0)[1]

        features_50.append([
            (nose_y - y1) / h_box,
            (down_y - y1) / h_box,
            (up_y - y1) / h_box
        ])

    # 不足 50 帧补齐
    while len(features_50) < 50:
        if len(features_50):
            features_50.append(features_50[-1])
        else:
            features_50.append([0.5, 0.5, 0.5])

    return np.array(features_50[:50])


# ==========================
# ❷ LSTM 预测
# ==========================
def predict_lstm(model, scaler, le, features_50, input_shape):

    # 填补维度不足
    if features_50.shape != input_shape:
        if features_50.shape[0] < input_shape[0]:
            pad = np.zeros((input_shape[0] - features_50.shape[0], input_shape[1]))
            features_50 = np.vstack([features_50, pad])
        if features_50.shape[1] > input_shape[1]:
            features_50 = features_50[:, :input_shape[1]]

    # 标准化
    flat = features_50.reshape(-1, features_50.shape[-1])
    scaled = scaler.transform(flat).reshape(1, *features_50.shape)

    prob = model.predict(scaled, verbose=0)[0]
    idx = np.argmax(prob)
    cls = le.inverse_transform([idx])[0]

    return cls, prob[idx], prob


# ==========================
# 重置跟踪数据
# ==========================
def reset_all_tracking_data(track_dict, box_dict, last_kp_dict, last_box_dict, track_history, incomplete_kp_count):
    print("未检测到任何人，重置所有跟踪数据...")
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
    lstm_model, lstm_scaler, lstm_le, input_shape = load_lstm_model()
    if lstm_model is None:
        exit(1)

    pose_model = YOLO("../yolo11m-pose.pt")
    cap = cv2.VideoCapture(r"C:\Users\StarCp\Downloads\Video\sd.mp4")
    # cap = cv2.VideoCapture(0)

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
                    confidence = 0

                    # ****** ❸ LSTM 预测部分 ******
                    if incomplete_kp_count[tid] >= INCOMPLETE_KP_THRESHOLD:
                        label = "INCOMPLETE KP"
                        color = (255, 165, 0)

                    elif len(track_dict[tid]) >= 50 and incomplete_kp_count[tid] == 0:
                        features_50 = extract_features_50frames(list(track_dict[tid]), list(box_dict[tid]))
                        cls, confidence, prob_all = predict_lstm(
                            lstm_model, lstm_scaler, lstm_le,
                            features_50, input_shape
                        )

                        if cls == "fall" and confidence > 0.7:
                            track_history[tid]['count'] += 1
                            if track_history[tid]['count'] >= 3:
                                track_history[tid]['last_prediction'] = "fall"
                        elif cls == "stand":
                            track_history[tid]['count'] = max(0, track_history[tid]['count'] - 1)
                            if track_history[tid]['count'] == 0:
                                track_history[tid]['last_prediction'] = "stand"

                        if track_history[tid]['last_prediction'] == "fall":
                            label = f"FALL {confidence:.2f}"
                            color = (0, 0, 255)
                        else:
                            label = f"STAND {confidence:.2f}"
                            color = (0, 255, 0)

                    x1, y1, x2, y2 = box.astype(int)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            else:
                no_person_frames += 1
        else:
            no_person_frames += 1

        if no_person_frames >= NO_PERSON_THRESHOLD:
            reset_all_tracking_data(track_dict, box_dict, last_kp_dict, last_box_dict,
                                    track_history, incomplete_kp_count)
            no_person_frames = 0

        cv2.imshow("Fall Detection - LSTM", frame)
        if cv2.waitKey(1) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
    print("处理完成")
