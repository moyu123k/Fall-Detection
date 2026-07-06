import os
import cv2
import joblib
from ultralytics import YOLO
import numpy as np
from tqdm import tqdm
import torch

image_path = "../video/video43_stand.mp4"
cap = cv2.VideoCapture(image_path)
width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
model = YOLO(r"../yolo11m-pose.pt")

frame_count = 0


def data_chuli(keypoints):
    """修改为与训练时一致的特征提取方式 - 150维"""
    svm_data = {}
    target_sum = len(keypoints)

    for track_id in range(1, target_sum + 1):
        if track_id not in keypoints:
            continue

        frames_data = keypoints[track_id]
        frame_indices = frames_data['frames']
        keypoints_list = frames_data['keypoints']

        # 存储所有帧的y坐标（与训练时一致）
        nose_y_list = []
        under_y_list = []
        up_y_list = []

        for i, frame_idx in enumerate(frame_indices):
            # 获取当前帧的关键点数据
            current_keypoints = keypoints_list[i]

            # 确保正确的形状 (17, 2)
            if len(current_keypoints.shape) == 3:
                kps = current_keypoints[0]  # 取第一个人的关键点
            else:
                kps = current_keypoints

            # 提取y坐标（与训练时一致）
            # 鼻子关键点 (索引0)
            nose_y = kps[0][1]
            # 下半身关键点 (索引11-16: 髋、膝、踝)
            under_y = np.mean(kps[11:17, 1])  # 下半身y坐标均值
            # 上半身关键点 (索引0-10: 头、肩、肘、腕)
            up_y = np.mean(kps[0:11, 1])  # 上半身y坐标均值

            nose_y_list.append(nose_y)
            under_y_list.append(under_y)
            up_y_list.append(up_y)

        # 如果帧数不足50，用最后一个值填充（与训练时保持一致）
        target_frames = 50  # 训练时的帧数
        current_frames = len(nose_y_list)

        if current_frames < target_frames:
            # 用最后一个值填充到50帧
            last_nose = nose_y_list[-1] if nose_y_list else 0
            last_under = under_y_list[-1] if under_y_list else 0
            last_up = up_y_list[-1] if up_y_list else 0

            nose_y_list.extend([last_nose] * (target_frames - current_frames))
            under_y_list.extend([last_under] * (target_frames - current_frames))
            up_y_list.extend([last_up] * (target_frames - current_frames))
        elif current_frames > target_frames:
            # 如果超过50帧，取前50帧
            nose_y_list = nose_y_list[:target_frames]
            under_y_list = under_y_list[:target_frames]
            up_y_list = up_y_list[:target_frames]

        # 归一化到0-1（与训练时一致）
        nose_y_array = np.array(nose_y_list) / height
        under_y_array = np.array(under_y_list) / height
        up_y_array = np.array(up_y_list) / height

        # 合并特征（与训练时一致：50鼻子 + 50下半身 + 50上半身 = 150维）
        features = np.concatenate([nose_y_array, under_y_array, up_y_array])

        svm_data[track_id] = {
            'features': features,
            'frames': frame_indices,
            'box': frames_data['box']
        }

    return svm_data


sum_keypoints_dict = {}
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    result = model.track(frame, persist=True, verbose=False)[0]

    if result.boxes.id is not None:
        track_ids = result.boxes.id.cpu().numpy().astype(int)
        boxes = result.boxes.xyxy.cpu().numpy()
        keypoints = result.keypoints.xy.cpu().numpy()

        for i, (track_id, box) in enumerate(zip(track_ids, boxes)):
            """
            遍历每一个目标
            """
            if track_id not in sum_keypoints_dict:
                sum_keypoints_dict[track_id] = {
                    'frames': [frame_count],
                    'keypoints': [keypoints[i]],  # 注意这里取对应的关键点
                    'box': [box]
                }
            else:
                sum_keypoints_dict[track_id]['frames'].append(frame_count)
                sum_keypoints_dict[track_id]['keypoints'].append(keypoints[i])  # 注意这里取对应的关键点
                sum_keypoints_dict[track_id]['box'].append(box)

    frame_count += 1

cap.release()
svm_data = data_chuli(sum_keypoints_dict)


def load_model():
    """统一加载模型"""
    try:
        print("正在加载模型文件...")

        if not os.path.exists('../svm_model.pkl'):
            print("错误: svm_model.pkl 文件不存在")
            return None, None, None

        # 使用 joblib 加载
        model_info = joblib.load('../svm_model.pkl')

        model = model_info['model']
        scaler = model_info['scaler']
        label_encoder = model_info['label_encoder']

        print("模型加载成功！")
        print(f"模型类型: {type(model)}")
        print(f"scaler类型: {type(scaler)}")
        print(f"标签类别: {label_encoder.classes_}")

        return model, scaler, label_encoder

    except Exception as e:
        print(f"加载失败: {e}")
        return None, None, None


def predict_with_scaling(model, scaler, features, label_encoder=None):
    """使用标准化进行预测"""
    if model is None or scaler is None:
        print("错误: 模型或scaler未加载")
        return None, None

    try:
        # 单样本处理
        if len(features.shape) == 1:
            features = features.reshape(1, -1)

        # 标准化特征
        features_scaled = scaler.transform(features)

        # 预测
        predictions = model.predict(features_scaled)

        # 获取概率
        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(features_scaled)
        else:
            probabilities = None

        # 如果有标签编码器，转换回原始标签
        if label_encoder is not None:
            predictions = label_encoder.inverse_transform(predictions)

        return predictions, probabilities

    except Exception as e:
        print(f"预测过程中出错: {e}")
        return None, None


# 主程序
if __name__ == "__main__":
    # 加载模型
    model, scaler, label_encoder = load_model()
    if model is None:
        exit(1)

    sums = len(svm_data)
    op = []

    for target_id in range(1, sums + 1):
        # 直接使用处理好的150维特征
        features = svm_data[target_id]['features']
        op.append(features)

    print(f"特征维度: {op[0].shape}")  # 应该是 (150,)

    # 对每个目标进行预测
    for i, features in enumerate(op):
        predictions, probabilities = predict_with_scaling(model, scaler, features, label_encoder)
        if predictions is not None:
            pred_class = predictions[0]
            confidence = max(probabilities[0])
            fall_prob = probabilities[0][0]  # fall的概率
            stand_prob = probabilities[0][1]  # stand的概率

            print(f"目标 {i + 1}: {pred_class}视频")
            print(f"  fall置信度: {fall_prob:.4f}")
            print(f"  stand置信度: {stand_prob:.4f}")
            print(f"  最大置信度: {confidence:.4f}")