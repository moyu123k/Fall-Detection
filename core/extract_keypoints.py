import cv2
from ultralytics import YOLO
import json
from tqdm import tqdm
import torch
import os

reflect_kpys = [
    "鼻子", "左眼", "右眼", "左耳", "右耳",
    "左肩", "右肩", "左肘", "右肘",
    "左手腕", "右手腕",
    "左髋", "右髋",
    "左膝", "右膝",
    "左脚踝", "右脚踝"
]

MIN_BOX_SIZE = 20  # 最小 bbox 尺寸

def chuli_danpricture(image_path, model_yolo):
    cap = cv2.VideoCapture(image_path)
    count = 0
    pbar = tqdm(desc="处理进度")

    filename = f'../video_data_FULL/video_data_{os.path.basename(image_path)}.txt'
    os.makedirs(os.path.dirname(filename), exist_ok=True)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        result = model_yolo.track(frame, persist=True, verbose=False)[0]
        if result.keypoints is None or result.keypoints.data.numel() == 0:
            continue

        count += 1
        boxes = result.boxes.xyxy
        track_ids = result.boxes.id

        for k in range(result.keypoints.data.shape[0]):
            track_id = int(track_ids[k]) if track_ids is not None else k
            keypoint_xy = result.keypoints.data[k, :, :2].cpu().numpy()

            x1, y1, x2, y2 = boxes[k].cpu().numpy()
            w_box = x2 - x1
            h_box = y2 - y1

            if w_box < MIN_BOX_SIZE or h_box < MIN_BOX_SIZE:
                continue

            # 归一化关键点
            keypoint_norm = [(float((x - x1)/w_box), float((y - y1)/h_box)) for x, y in keypoint_xy]

            # 写入文件
            dict_kps = {f"{reflect_kpys[i]}关键点": keypoint_norm[i] for i in range(17)}
            dict_kps['box'] = [float(x1), float(y1), float(x2), float(y2)]

            with open(filename, 'a', encoding='utf-8') as file:
                file.write(f"===第{count}帧,追踪ID:{track_id} ===\n")
                json.dump(dict_kps, file, ensure_ascii=False, indent=4)
                file.write('\n')

        pbar.update(1)

    pbar.close()
    cap.release()
    cv2.destroyAllWindows()
    print(f"{image_path} 处理完成！共 {count} 帧")
    print(f"归一化关键点 + box 已保存到 {filename}")

if __name__ == '__main__':
    model = YOLO("../yolo11m-pose.pt")
    model.to('cuda')
    image_path = r'../test_video/video6_fall.mp4'
    chuli_danpricture(image_path, model_yolo=model)



# import cv2
# from ultralytics import YOLO
# import json
# import numpy as np
# from tqdm import tqdm
# import torch
# # 检查CUDA是否可用
# print(f"CUDA available: {torch.cuda.is_available()}")
# print(f"CUDA device count: {torch.cuda.device_count()}")
# if torch.cuda.is_available():
#     print(f"Current device: {torch.cuda.current_device()}")
#     print(f"Device name: {torch.cuda.get_device_name()}")
#
#
# def chuli_danpricture(image_path,id,model_yolo):
#     panduan = True
#     print(f"-----------{image_path}开始---------")
#     cap = cv2.VideoCapture(image_path)
#     count = 0
#     reflect_kpys = [
#         "鼻子",  # 0 - nose
#         "左眼",  # 1 - left_eye
#         "右眼",  # 2 - right_eye
#         "左耳",  # 3 - left_ear
#         "右耳",  # 4 - right_ear
#         "左肩",  # 5 - left_shoulder
#         "右肩",  # 6 - right_shoulder
#         "左肘",  # 7 - left_elbow
#         "右肘",  # 8 - right_elbow
#         "左手腕",  # 9 - left_wrist
#         "右手腕",  # 10 - right_wrist
#         "左髋",  # 11 - left_hip
#         "右髋",  # 12 - right_hip
#         "左膝",  # 13 - left_knee
#         "右膝",  # 14 - right_knee
#         "左脚踝",  # 15 - left_ankle
#         "右脚踝"  # 16 - right_ankle
#     ]
#     pbar = tqdm(total=50, desc="处理进度")
#     image_list = []
#     width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
#     height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
#     while True:
#         previous_frame = {}
#         dict_kps = {}
#         ret, frame = cap.read()
#
#         # 如果读取到最后一帧，退出循环
#         if not ret:
#             break
#
#         result = model_yolo.track(frame, persist=True, verbose=False)[0]
#         # 完整的空值检查
#         if (result.keypoints is None or
#                 result.keypoints.data.numel() == 0 or  # 检查是否为空张量
#                 result.keypoints.data.size(0) == 0):  # 检查第0维度是否为0
#
#             print(f"第{count+1}帧没有识别出关键点！！！")
#             print(f"关键点数据形状: {result.keypoints.data.shape if result.keypoints else 'None'}")
#             panduan = False
#             continue
#         count += 1
#         for k in range(result.keypoints.data.shape[0]):
#
#             # ★ 新增：获取稳定追踪ID
#             track_id = int(result.boxes.id[k]) if result.boxes.id is not None else k
#
#             print(f"------处理 trackID={track_id} 的骨骼-----")
#
#             ketpoint = result.keypoints.data[:, :, :2][k].tolist()
#             keys = []
#             for i in range(17):
#                 keys.append(f'{reflect_kpys[i]}关键点:')
#             dict_kps = {keys[j]: ketpoint[j] for j in range(len(keys))}
#
#             file_name = image_path.split("\\")[1] if "\\" in image_path else image_path
#
#             if panduan == True:
#                 filename = f'video_data_FULL/video_data_{file_name}_withd_{width}_height_{height}_FULL.txt'
#                 with open(filename, 'a', encoding='utf-8') as file:
#                     file.write(f'===第{count}帧,追踪ID:{track_id} ===\n')
#                     json.dump(dict_kps, file, ensure_ascii=False, indent=4)
#             else:
#                 filename = f'video_data_NOTFULL/video_data_{file_name}_withd_{width}_height_{height}_NOTFULL.txt'
#                 with open(filename, 'a', encoding='utf-8') as file:
#                     file.write(f'=== 第{count}帧,追踪ID:{track_id} ===\n')
#                     json.dump(dict_kps, file, ensure_ascii=False, indent=4)
#
#         pbar.update(1)
#
#     # 释放资源
#     pbar.close()
#     print(f"{image_path}处理完成！")
#     print(f"当前视频总共{count}帧")
#     cap.release()
#     cv2.destroyAllWindows()
#
#
# if __name__ == '__main__':
#
#     model = YOLO("yolo11m-pose.pt")
#     model.to('cuda')
#     image_path = r'test2.mp4'
#     chuli_danpricture(image_path,1,model)
