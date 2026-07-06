import os
import cv2
import joblib
from ultralytics import YOLO
import numpy as np
import torch
import tensorflow as tf

# 关键点名称
reflect_kpys = [
    "鼻子", "左眼", "右眼", "左耳", "右耳",
    "左肩", "右肩", "左肘", "右肘",
    "左手腕", "右手腕", "左髋", "右髋",
    "左膝", "右膝", "左脚踝", "右脚踝"
]

# 视频路径
image_path = "../video/video67_stand.mp4"

# 打开视频
cap = cv2.VideoCapture(image_path)
width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)

# 加载YOLO姿态模型
model = YOLO(r"../yolo11m-pose.pt")

frame_count = 0

# 数据处理：按目标整理关键点
def data_chuli(keypoints):
    svm_data = {}
    traget_sum = len(keypoints)
    for track_id in range(1, traget_sum+1):
        for frame_cnt in keypoints[track_id]['frames']:
            up_kpys = np.array(keypoints[track_id]['keypoints'][frame_cnt][0][[0,1,2,3,4,5,6,7,8,9,10]])
            up_kpys = np.mean(up_kpys, axis=0)
            under_kps = np.array(keypoints[track_id]['keypoints'][frame_cnt][0][[11,12,13,14,15,16]])
            under_kps = np.mean(under_kps, axis=0)
            nose_kps = np.array(keypoints[track_id]['keypoints'][frame_cnt][0][0])
            if track_id not in svm_data:
                svm_data[track_id] = {
                    'up_keypoints': [up_kpys],
                    'under_keypoints': [under_kps],
                    'nose_keypoints': [nose_kps]
                }
            else:
                svm_data[track_id]['up_keypoints'].append(up_kpys)
                svm_data[track_id]['under_keypoints'].append(under_kps)
                svm_data[track_id]['nose_keypoints'].append(nose_kps)
        svm_data[track_id]['frames'] = keypoints[track_id]['frames']
        svm_data[track_id]['box'] = keypoints[track_id]['box']
    return svm_data

# 读取视频帧并跟踪关键点
sum_keypoints_dict = {}
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    result = model.track(frame, persist=True, verbose=False)[0]
    if result.boxes.id is None:
        print("没有检测到目标")
        break

    track_ids = result.boxes.id.cpu().numpy().astype(int)
    boxes = result.boxes.xyxy.cpu().numpy()
    keypoints = result.keypoints.xy.cpu().numpy()

    for track_id, box in zip(track_ids, boxes):
        if track_id not in sum_keypoints_dict:
            sum_keypoints_dict[track_id] = {
                'frames': [frame_count],
                'keypoints': [keypoints],
                'box': [box]
            }
        else:
            sum_keypoints_dict[track_id]['frames'].append(frame_count)
            sum_keypoints_dict[track_id]['keypoints'].append(keypoints)
            sum_keypoints_dict[track_id]['box'].append(box)

    frame_count += 1

svm_data = data_chuli(sum_keypoints_dict)

# 加载CNN模型
def load_cnn_model():
    try:
        print("正在加载CNN模型...")
        model_info = joblib.load('../cnn_model_info.pkl')
        model = tf.keras.models.load_model('../cnn_model.h5')
        scaler = model_info['scaler']
        label_encoder = model_info['label_encoder']
        input_shape = model_info['input_shape']
        print("CNN模型加载成功！")
        print(f"输入形状: {input_shape}")
        print(f"标签类别: {label_encoder.classes_}")
        return model, scaler, label_encoder, input_shape
    except Exception as e:
        print(f"CNN模型加载失败: {e}")
        return None, None, None, None

# 使用CNN预测
def predict_with_cnn(model, scaler, label_encoder, input_shape, features):
    if model is None:
        print("错误: CNN模型未加载")
        return None, None
    try:
        # reshape到(1,50,6)
        features_reshaped = features.reshape(1, 50, 6)

        # 标准化
        original_shape = features_reshaped.shape
        features_flattened = features_reshaped.reshape(-1, 6)
        features_scaled = scaler.transform(features_flattened)
        features_scaled = features_scaled.reshape(original_shape)

        # 预测
        predictions = model.predict(features_scaled, verbose=0)
        predicted_class_idx = np.argmax(predictions[0])
        probabilities = predictions[0]
        predicted_class = label_encoder.inverse_transform([predicted_class_idx])[0]
        return [predicted_class], probabilities
    except Exception as e:
        print(f"CNN预测过程中出错: {e}")
        return None, None

# 主程序
if __name__ == "__main__":
    cnn_model, cnn_scaler, cnn_label_encoder, input_shape = load_cnn_model()
    sums = len(svm_data)
    op = []

    for target_id in range(1, sums+1):
        features_list = []

        for frame_idx, (frame_no, box) in enumerate(zip(svm_data[target_id]['frames'], svm_data[target_id]['box'])):
            x1, y1, x2, y2 = box
            w_box = x2 - x1
            h_box = y2 - y1
            if w_box < 1 or h_box < 1:
                continue

            # 获取关键点原始坐标
            nose_xy = svm_data[target_id]['nose_keypoints'][frame_idx]
            under_xy = svm_data[target_id]['under_keypoints'][frame_idx]
            up_xy = svm_data[target_id]['up_keypoints'][frame_idx]

            # 归一化到bbox
            nose_xy_norm = [(nose_xy[0]-x1)/w_box, (nose_xy[1]-y1)/h_box]
            under_xy_norm = [(under_xy[0]-x1)/w_box, (under_xy[1]-y1)/h_box]
            up_xy_norm = [(up_xy[0]-x1)/w_box, (up_xy[1]-y1)/h_box]

            features_list.append(nose_xy_norm + under_xy_norm + up_xy_norm)

        features_array = np.array(features_list)
        op.append(features_array)

    print(f"特征维度示例: {op[0].shape}")

    # CNN预测
    for i, features in enumerate(op):
        predictions, probabilities = predict_with_cnn(
            cnn_model, cnn_scaler, cnn_label_encoder, input_shape, features
        )
        if predictions is not None:
            pred_class = predictions[0]
            fall_prob = probabilities[0]
            stand_prob = probabilities[1]
            print(f"\n目标 {i+1} 预测结果:")
            print(f"  类别: {pred_class}")
            print(f"  fall置信度: {fall_prob:.4f}")
            print(f"  stand置信度: {stand_prob:.4f}")
