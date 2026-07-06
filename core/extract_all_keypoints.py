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
    """获取指定文件夹中的图片信息，并提取文件名中的宽高"""
    image_extensions = ['*.txt']  # 可以添加更多格式

    # 切换到指定文件夹
    original_dir = os.getcwd()
    os.chdir(folder_path)

    image_files = set()  # 自动去重
    for extension in image_extensions:
        image_files.update(glob.glob(extension))
        image_files.update(glob.glob(extension.upper()))

    # 切换回原目录
    os.chdir(original_dir)

    # **确保顺序一致**
    image_files = sorted(image_files)

    # 转回列表并获取完整路径
    full_paths = [os.path.join(folder_path, f) for f in image_files]

    # 提取每个文件的宽高信息（正则）
    file_sizes = []
    for filename in image_files:
        nums = re.findall(r"\d+", filename)

        if len(nums) < 2:
            print(f"⚠️ 文件名中未找到宽高数字，已跳过: {filename}")
            continue

        width, height = int(nums[-2]), int(nums[-1])
        file_sizes.append((width, height))

    print(f"文件夹 '{folder_path}' 中的文件个数: {len(full_paths)}")
    print("文件信息:")
    for i, (path, (width, height)) in enumerate(zip(full_paths, file_sizes), 1):
        print(f"{i}. {path} - 尺寸: {width}x{height}")

    return full_paths, file_sizes

def read_frame_data(path):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    frames = {}          # frames[frame_num][track_id] = data
    target_counts = {}   # 记录每帧的目标个数

    pattern = r"===第(\d+)帧,追踪ID:(\d+)\s*===\s*(\{.*?\})(?=\s*===|$)"
    matches = re.findall(pattern, text, re.DOTALL)

    for frame_num, track_id, json_str in matches:
        try:
            data = json.loads(json_str)

            # 初始化帧数据结构
            if frame_num not in frames:
                frames[frame_num] = {}
                target_counts[frame_num] = 0

            # 添加目标数据
            frames[frame_num][f"target_{track_id}"] = data
            target_counts[frame_num] += 1

        except json.JSONDecodeError as e:
            print(f"帧 {frame_num} 目标 {track_id} JSON 解析失败: {e}")
            continue

    return frames, target_counts
folder_path = r'../video_data_FULL'
images ,file_sizes = get_image_info(folder_path)

reflect_kpys = [
    "鼻子",  # 0 - nose
    "左眼",  # 1 - left_eye
    "右眼",  # 2 - right_eye
    "左耳",  # 3 - left_ear
    "右耳",  # 4 - right_ear
    "左肩",  # 5 - left_shoulder
    "右肩",  # 6 - right_shoulder
    "左肘",  # 7 - left_elbow
    "右肘",  # 8 - right_elbow
    "左手腕",  # 9 - left_wrist
    "右手腕",  # 10 - right_wrist
    "左髋",  # 11 - left_hip
    "右髋",  # 12 - right_hip
    "左膝",  # 13 - left_knee
    "右膝",  # 14 - right_knee
    "左脚踝",  # 15 - left_ankle
    "右脚踝"  # 16 - right_ankle
]


kep_sum_all = []

# # 读取
for img_ph,wh_sum in zip(images,file_sizes):
    print(f"-------{img_ph}-------")
    data,target_counts = read_frame_data(img_ph)
    # print(data)
    # print(target_counts)
    # print(data['1']['1'][reflect_kpys[0]+'关键点:'])
    kep_sum = []
    for j in range(1,51):
        cnt = 0
        g = str(j)
        for k in range(target_counts[g]):
            keds_x = 0.0
            keds_y = 0.0
            print(f"第{j}帧，第{k+1}个目标")
            p = "target_" + str(k+1)
            for i in range(17):
                kp = data[g][p][reflect_kpys[i] + '关键点:']
                # print(kp)
                print(f"第{j}帧关键点:{reflect_kpys[i]}:{kp}")
                if type(data[g][p][reflect_kpys[i] + '关键点:']) == type([1, 2]):
                    cnt += 1
                keds_x += kp[0]
                keds_y += kp[1]
                print(keds_x,keds_y)
            name_part = img_ph.split("video_data_")[-1]
            video_name = name_part.split("_")[0]
            with open(fr"../up_keypoints\output_{video_name}.txt", "a", encoding="utf-8") as f:
                f.write(f"第{j}帧，第{k+1}个目标")
                f.write("\n")
                f.write(f"[{keds_x/wh_sum[0]/17},{keds_y/wh_sum[1]/17}]\n")


#             kep_sum.append([keds_x/cnt,keds_y/cnt])
#             name_part = img_ph.split("video_data_")[-1]
#             video_name = name_part.split("_")[0]
#
#             with open(fr"up_keypoints\output_{video_name}.txt", "w", encoding="utf-8") as f:
#                 f.write(f"第{j}帧,第{k}个目标")
#                 for item in kep_sum:
#
#                     f.write(f"{item}\n")
#             break
#         break
#         kep_sum_all.append(kep_sum)
#
#
# print(kep_sum_all)
#
#
#
#
