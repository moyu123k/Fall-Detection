from extract_keypoints import *
import cv2
from ultralytics import YOLO
import json
import numpy as np
from tqdm import tqdm
import torch
import glob
import os
import re

def get_image_info(folder_path):
    """获取指定文件夹中的图片信息"""
    image_extensions = ['*.mp4', '*.avi', '*.mov','*.txt']  # 可以添加更多格式

    # 切换到指定文件夹
    original_dir = os.getcwd()
    os.chdir(folder_path)

    image_files = set()  # 使用集合自动去重
    for extension in image_extensions:
        image_files.update(glob.glob(extension))
        image_files.update(glob.glob(extension.upper()))

    # 切换回原目录
    os.chdir(original_dir)

    # 转回列表并获取完整路径
    full_paths = [os.path.join(folder_path, f) for f in image_files]

    print(f"文件夹 '{folder_path}' 中的视频个数: {len(full_paths)}")
    print("视频路径列表:")
    for i, path in enumerate(full_paths, 1):
        print(f"{i}. {path}")

    return full_paths


folder_path = r'../video'
images = get_image_info(folder_path)
print(images)

print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA device count: {torch.cuda.device_count()}")
if torch.cuda.is_available():
    print(f"Current device: {torch.cuda.current_device()}")
    print(f"Device name: {torch.cuda.get_device_name()}")



model = YOLO("../yolo11n.pt")
model.to('cuda')
model1 = YOLO("../yolo11m-pose.pt")
model1.to('cuda')

id = 0
for img_path in tqdm(images):
    id += 1
    model1 = YOLO("../yolo11m-pose.pt")  # 每个视频重新加载或重置 tracker
    model1.to('cuda')
    chuli_danpricture(img_path,  model1)


folder_path2 = r'../video_data_FULL'

from collections import Counter

def check_and_delete_files(folder_path):
    """检查并删除任何目标帧数少于50的文件"""
    txt_files = [f for f in os.listdir(folder_path) if f.endswith('.txt')]

    for filename in txt_files:
        file_path = os.path.join(folder_path, filename)

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()

            # 获取所有追踪ID（目标ID）
            track_id_pattern = r'追踪ID:(\d+)'
            track_id_matches = re.findall(track_id_pattern, content)

            if not track_id_matches:
                os.remove(file_path)
                print(f"无追踪目标，删除: {filename}")
                continue

            # 统计每个目标出现的帧数
            target_frame_count = Counter(track_id_matches)

            # 检查是否有任何目标的帧数少于50
            has_invalid_target = any(count < 50 for count in target_frame_count.values())

            if has_invalid_target:
                os.remove(file_path)
                print(f"有目标帧数少于50，删除: {filename}")
                # 打印详细信息（可选）
                for target_id, count in target_frame_count.items():
                    if count < 50:
                        print(f"  目标{target_id}: 只有{count}帧")

        except FileNotFoundError:
            print(f"文件已不存在: {filename}")
        except Exception as e:
            print(f"处理文件 {filename} 时出错: {e}")


# 使用示例
check_and_delete_files(folder_path2)