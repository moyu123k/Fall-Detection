import os
import re
import glob
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils import resample
import joblib

import tensorflow as tf
from tensorflow.keras import layers, models


# -------------------------
# 1. 工具函数
# -------------------------
def natural_sort_key(text):
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r'(\d+)', text)]


def get_videos_status(folder_path):
    files = sorted(os.listdir(folder_path), key=natural_sort_key)
    pattern = r"(fall|sit|pao|zou|stand|dun)"
    status_list = []
    for file in files:
        match = re.search(pattern, file, re.IGNORECASE)
        if match:
            matched_word = match.group(1)
            print(f"文件: {file} -> 匹配到: '{matched_word}'")
            status_list.append(matched_word)
    return status_list


def get_video_status(file):
    pattern = r"(fall|sit|pao|zou|stand|dun)"
    match = re.search(pattern, file, re.IGNORECASE)
    if match:
        return match.group(1)


def get_image_info(folder_path):
    original_dir = os.getcwd()
    os.chdir(folder_path)
    image_extensions = ['*.txt']
    image_files = set()
    for ext in image_extensions:
        image_files.update(glob.glob(ext))
        image_files.update(glob.glob(ext.upper()))
    os.chdir(original_dir)

    image_files = sorted(image_files, key=natural_sort_key)
    full_paths = [os.path.join(folder_path, f) for f in image_files]

    file_sizes = []
    for f in image_files:
        nums = re.findall(r"\d+", f)
        if len(nums) < 2:
            print(f"⚠️ 文件名中未找到宽高数字，已跳过: {f}")
            continue
        width, height = int(nums[-2]), int(nums[-1])
        file_sizes.append((width, height))

    print(f"文件夹 '{folder_path}' 中的文件个数: {len(full_paths)}")
    return full_paths, file_sizes


def read_kys(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    pattern = r'第\d+帧，第(\d+)个目标\s*\n\s*\[([\d.]+),([\d.]+)\]'
    matches = re.findall(pattern, content)

    samples = {}
    for target_num, x, y in matches:
        target_num = int(target_num)
        if target_num not in samples:
            samples[target_num] = []
        samples[target_num].append([float(x), float(y)])

    return samples


# -------------------------
# 2. 数据加载与处理
# -------------------------
def load_data_x():
    folder1_path, folder2_path, folder3_path = folders_sum
    nose_sum, under_sum, up_sum = [], [], []
    target_duo_ji = {}

    # 鼻子关键点
    nose_images, _ = get_image_info(folder1_path)
    jssuo = 0
    for file_name in nose_images:
        nose_kys = read_kys(file_name)
        for i in range(len(nose_kys)):
            nose_sum.append(nose_kys[i + 1])
            if i + 1 > 1:
                target_duo_ji[jssuo + 1] = get_video_status(file_name)
        jssuo += 1

    # 下半身关键点
    under_images, _ = get_image_info(folder2_path)
    for file_name in under_images:
        under_kys = read_kys(file_name)
        for i in range(len(under_kys)):
            under_sum.append(under_kys[i + 1])

    # 上半身关键点
    up_images, _ = get_image_info(folder3_path)
    for file_name in up_images:
        up_kys = read_kys(file_name)
        for i in range(len(up_kys)):
            up_sum.append(up_kys[i + 1])

    count = len(nose_sum)
    data_sum = []

    def adjust_sequence(seq, target_length=50):
        if seq is None or len(seq) == 0:
            return [0.0] * target_length
        if len(seq) > target_length:
            return seq[:target_length]
        elif len(seq) < target_length:
            last_value = seq[-1]
            return list(seq) + [last_value] * (target_length - len(seq))
        else:
            return list(seq)

    for i in range(count):
        nose_seq = np.array(nose_sum[i])[:, 1] if len(nose_sum[i]) > 0 else []
        under_seq = np.array(under_sum[i])[:, 1] if len(under_sum[i]) > 0 else []
        up_seq = np.array(up_sum[i])[:, 1] if len(up_sum[i]) > 0 else []

        nose_seq = adjust_sequence(nose_seq, 50)
        under_seq = adjust_sequence(under_seq, 50)
        up_seq = adjust_sequence(up_seq, 50)

        combined_features = []
        for t in range(50):
            frame_features = [nose_seq[t], under_seq[t], up_seq[t]]
            combined_features.append(frame_features)

        data_sum.append(combined_features)

    data_sum = np.array(data_sum)
    print(f"数据形状: {data_sum.shape}")
    return data_sum, target_duo_ji


def load_data_y(target_duo_ji):
    folder_path = "../nose_keypoints"
    y = get_videos_status(folder_path)

    for key in target_duo_ji:
        y.insert(key, target_duo_ji[key])

    y = ['stand' if label == 'stand' else 'fall' for label in y]

    return y


# -------------------------
# 3. 数据平衡
# -------------------------
def strict_balance_data(x, y):
    x, y = np.array(x), np.array(y)
    unique_classes, counts = np.unique(y, return_counts=True)
    print(f"平衡前类别分布: {dict(zip(unique_classes, counts))}")

    min_count = min(counts)
    print(f"每类样本数量统一为: {min_count}")

    balanced_x, balanced_y = [], []
    for class_label in unique_classes:
        mask = y == class_label
        x_class = x[mask]
        y_class = y[mask]
        if len(x_class) > min_count:
            idx = np.random.choice(len(x_class), min_count, replace=False)
            x_class, y_class = x_class[idx], y_class[idx]

        balanced_x.extend(x_class)
        balanced_y.extend(y_class)

    balanced_x = np.array(balanced_x)
    balanced_y = np.array(balanced_y)

    unique_after, counts_after = np.unique(balanced_y, return_counts=True)
    print(f"平衡后类别分布: {dict(zip(unique_after, counts_after))}")

    return balanced_x, balanced_y


# -------------------------
# 4. CNN训练
# -------------------------
def train_cnn(x_train, y_train):
    print("\n=== CNN训练 ===")
    x_train, y_train = strict_balance_data(x_train, y_train)

    le = LabelEncoder()
    y_train_encoded = le.fit_transform(y_train)

    scaler = StandardScaler()
    orig_shape = x_train.shape
    x_scaled = scaler.fit_transform(
        x_train.reshape(-1, x_train.shape[-1])
    ).reshape(orig_shape)

    x_tr, x_val, y_tr, y_val = train_test_split(
        x_scaled, y_train_encoded, test_size=0.2, random_state=42, stratify=y_train_encoded
    )

    model = models.Sequential([
        layers.Input(shape=(50, 3)),
        layers.Conv1D(64, 5, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(2),

        layers.Conv1D(128, 5, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(2),

        layers.Conv1D(256, 3, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.GlobalAveragePooling1D(),

        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),

        layers.Dense(64, activation='relu'),
        layers.Dropout(0.3),

        layers.Dense(len(le.classes_), activation='softmax')
    ])

    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    model.summary()

    model.fit(x_tr, y_tr, validation_data=(x_val, y_val),
              epochs=100, batch_size=32, verbose=1)

    train_acc = model.evaluate(x_tr, y_tr, verbose=0)[1]
    val_acc = model.evaluate(x_val, y_val, verbose=0)[1]
    print(f"训练准确率: {train_acc:.4f}, 验证准确率: {val_acc:.4f}")

    model.save('../cnn_model.h5')
    joblib.dump({'model': model, 'scaler': scaler,
                 'label_encoder': le, 'input_shape': (50, 3)}, '../cnn_model_info.pkl')

    print("CNN模型保存成功！")
    return model


# -------------------------
# 5. LSTM训练
# -------------------------
def train_lstm(x_train, y_train):
    print("\n=== LSTM训练 ===")
    x_train, y_train = strict_balance_data(x_train, y_train)

    le = LabelEncoder()
    y_train_encoded = le.fit_transform(y_train)

    scaler = StandardScaler()
    orig_shape = x_train.shape
    x_scaled = scaler.fit_transform(
        x_train.reshape(-1, x_train.shape[-1])
    ).reshape(orig_shape)

    x_tr, x_val, y_tr, y_val = train_test_split(
        x_scaled, y_train_encoded, test_size=0.2,
        random_state=42, stratify=y_train_encoded
    )

    model = models.Sequential([
        layers.Input(shape=(50, 3)),

        layers.LSTM(64, return_sequences=True),
        layers.Dropout(0.3),

        layers.LSTM(32),
        layers.Dropout(0.3),

        layers.Dense(32, activation='relu'),
        layers.Dropout(0.2),

        layers.Dense(len(le.classes_), activation='softmax')
    ])

    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    model.summary()

    model.fit(x_tr, y_tr, validation_data=(x_val, y_val),
              epochs=80, batch_size=32, verbose=1)

    train_acc = model.evaluate(x_tr, y_tr, verbose=0)[1]
    val_acc = model.evaluate(x_val, y_val, verbose=0)[1]
    print(f"训练准确率: {train_acc:.4f}, 验证准确率: {val_acc:.4f}")

    model.save('../lstm_model.h5')
    joblib.dump({'model': model, 'scaler': scaler,
                 'label_encoder': le, 'input_shape': (50, 3)}, '../lstm_model_info.pkl')

    print("LSTM模型保存成功！")
    return model


# -------------------------
# 6. SVM训练
# -------------------------
def train_svm(x_train, y_train):
    print("\n=== SVM训练 ===")
    x_train, y_train = strict_balance_data(x_train, y_train)

    x_train_flat = x_train.reshape(x_train.shape[0], -1)

    le = LabelEncoder()
    y_train_encoded = le.fit_transform(y_train)

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_train_flat)

    from sklearn import svm
    model = svm.SVC(kernel='rbf', C=1.0, gamma='scale',
                    probability=True, class_weight='balanced', random_state=42)

    model.fit(x_scaled, y_train_encoded)

    y_pred = model.predict(x_scaled)
    print("混淆矩阵:\n", confusion_matrix(y_train_encoded, y_pred))
    print("分类报告:\n", classification_report(y_train_encoded, y_pred, target_names=le.classes_))

    joblib.dump({'model': model, 'scaler': scaler,
                 'label_encoder': le, 'input_shape': x_train_flat.shape[1:]},
                '../svm_model.pkl')

    print("SVM模型保存成功！")
    return model


# -------------------------
# 7. 主程序
# -------------------------
if __name__ == '__main__':
    folders_sum = ['../nose_keypoints', '../under_keypoints', '../up_keypoints']

    x_train, target_duo_ji = load_data_x()
    y_train = load_data_y(target_duo_ji)

    print(f"原始数据形状: {x_train.shape}, 样本数量: {len(y_train)}")
    print(f"原始标签分布: {np.unique(y_train, return_counts=True)}")

    choice = input("选择训练模型 (1: SVM, 2: CNN, 3: LSTM): ").strip()

    if choice == "3":
        train_lstm(x_train, y_train)
    elif choice == "2":
        train_cnn(x_train, y_train)
    else:
        train_svm(x_train, y_train)
