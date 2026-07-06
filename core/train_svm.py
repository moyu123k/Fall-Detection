import os
import pickle
import re
import glob
import numpy as np
import numpy as np
from sklearn import svm
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn import svm

import joblib
def natural_sort_key(text):
    """自然排序键函数"""
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r'(\d+)', text)]


def get_videos_status(folder_path):
    files = os.listdir(folder_path)
    files = sorted(files, key=natural_sort_key)
    pattern = r"(fall|sit|pao|zou|stand|dun)"
    status_list = []
    for file in files:
        match = re.search(pattern, file, re.IGNORECASE)
        if match:
            matched_word = match.group(1)  # 获取匹配到的具体单词
            print(f"文件: {file} -> 匹配到: '{matched_word}'")
            status_list.append(matched_word)
    return status_list
# print(get_videos_status(r"nose_keypoints"))



def get_video_status(file):
    pattern = r"(fall|sit|pao|zou|stand|dun)"
    match = re.search(pattern, file, re.IGNORECASE)
    if match:
        matched_word = match.group(1)  # 获取匹配到的具体单词
    return matched_word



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

    # **使用自然排序确保顺序一致**
    image_files = sorted(image_files, key=natural_sort_key)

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


def read_kys(file_path):
    """读取nose_video1_fall.txt文件，每个目标作为一个样本"""
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # 匹配格式：第1帧，第1个目标 [x,y]
    pattern = r'第\d+帧，第(\d+)个目标\s*\n\s*\[([\d.]+),([\d.]+)\]'
    matches = re.findall(pattern, content)

    # 按目标分组坐标
    samples = {}
    for target_num, x, y in matches:
        target_num = int(target_num)
        if target_num not in samples:
            samples[target_num] = []
        samples[target_num].append([float(x), float(y)])

    return samples

def load_data_x():
    folder1_path = folders_sum[0]
    folder2_path = folders_sum[1]
    folder3_path = folders_sum[2]
    nose_sum = []
    under_sum = []
    up_sum = []
    target_duo_ji = {}

#############################################################################
#鼻子关键点
    nose_images, _ = get_image_info(folder1_path)
    jssuo = 0
    for file_name in nose_images:
        nose_kys = read_kys(file_name)
        target_nums = len(nose_kys)
        for i in range(target_nums):
            nose_sum.append(nose_kys[i+1])
            if i + 1 > 1:
                target_duo_ji[jssuo+1] = get_video_status(file_name)
        jssuo += 1

#################################################################################
#下半身关键点
    under_images, _ = get_image_info(folder2_path)
    for file_name in under_images:
        under_kys = read_kys(file_name)
        target_nums = len(under_kys)
        for i in range(target_nums):
            under_sum.append(under_kys[i+1])

##################################################################################
#上半身关键点
    up_images, _ = get_image_info(folder3_path)
    for file_name in under_images:
        up_kys = read_kys(file_name)
        target_nums = len(up_kys)
        for i in range(target_nums):
            up_sum.append(up_kys[i+1])

    count = len(nose_sum)

    data_sum = []
    nose_sum = np.array(nose_sum)
    under_sum = np.array(under_sum)
    up_sum = np.array(up_sum)
    for i in range(count):
        print(nose_sum[i][:,1])
        # 选取y坐标
        flat1 = nose_sum[i][:,1]
        flat2 = under_sum[i][:,1]
        flat3 = up_sum[i][:,1]
        data_sum.append( np.concatenate([flat1, flat2, flat3]))
    data_sum = np.array(data_sum)

    return  data_sum,target_duo_ji
def load_data_y(target_duo_ji):
    folder_path = "../nose_keypoints"
    # full_paths,_ = get_image_info(folder_path)
    y = get_videos_status(folder_path)
    for key in target_duo_ji:
        y.insert(key,target_duo_ji[key])
    count = len(y)
    for i in range(count):
        if y[i] != 'fall':
            y[i] = 'stand'

    return y


def train(x_train, y_train):
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    from sklearn import svm
    import joblib

    # 检查数据分布
    unique, counts = np.unique(y_train, return_counts=True)
    print(f"类别分布: {dict(zip(unique, counts))}")

    # 计算类别权重
    from sklearn.utils.class_weight import compute_class_weight
    class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    class_weight_dict = dict(zip(np.unique(y_train), class_weights))
    print(f"类别权重: {class_weight_dict}")

    # 训练模型 - 添加类别权重
    le = LabelEncoder()
    y_train_encoded = le.fit_transform(y_train)
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)

    # 使用类别权重
    model = svm.SVC(
        kernel='rbf',
        C=1.0,
        gamma='scale',
        random_state=42,
        probability=True,
        class_weight='balanced'  # 自动平衡类别权重
    )
    model.fit(x_train_scaled, y_train_encoded)

    # 详细评估
    from sklearn.metrics import classification_report, confusion_matrix
    y_pred = model.predict(x_train_scaled)

    print("\n=== 训练集评估 ===")
    print("混淆矩阵:")
    print(confusion_matrix(y_train_encoded, y_pred))
    print("\n分类报告:")
    print(classification_report(y_train_encoded, y_pred, target_names=le.classes_))

    train_score = model.score(x_train_scaled, y_train_encoded)
    print(f"训练准确率: {train_score:.4f}")

    # 保存模型
    model_info = {
        'model': model,
        'scaler': scaler,
        'label_encoder': le
    }

    joblib.dump(model_info, '../svm_model.pkl')
    print("模型保存成功！")
    return model_info
if __name__ == '__main__':
    folders_sum = ['../nose_keypoints', '../under_keypoints', '../up_keypoints']
    file_sum = ['nose', 'under', 'up']
    x_train , target_duo_ji = load_data_x()
    y_train = load_data_y(target_duo_ji)
    print(len(y_train))
    print(y_train)
    print(x_train.shape)

    print("-------开始训练----------")
    train(x_train, y_train)