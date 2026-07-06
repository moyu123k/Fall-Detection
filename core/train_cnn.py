import os
import re
import glob
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import joblib

# 深度学习改为 PyTorch
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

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

    # 修复的 adjust_sequence 函数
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

    # 确保每个样本有50帧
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
# 3. 数据平衡函数
# -------------------------
def strict_balance_data(x, y):
    x, y = np.array(x), np.array(y)
    unique_classes, counts = np.unique(y, return_counts=True)
    print(f"平衡前类别分布: {dict(zip(unique_classes, counts))}")
    min_count = min(counts)
    print(f"每类样本数量统一为: {min_count}")

    balanced_x, balanced_y = [], []
    for class_label in unique_classes:
        class_mask = y == class_label
        x_class = x[class_mask]
        y_class = y[class_mask]
        if len(x_class) > min_count:
            idx = np.random.choice(len(x_class), min_count, replace=False)
            x_class, y_class = x_class[idx], y_class[idx]
        balanced_x.extend(x_class)
        balanced_y.extend(y_class)

    balanced_x = np.array(balanced_x)
    balanced_y = np.array(balanced_y)
    return balanced_x, balanced_y

# -------------------------
# 4. PyTorch CNN 模型
# -------------------------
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
        x = x.transpose(1, 2)      # (batch, 3, 50)
        x = self.conv(x)
        x = self.gap(x).squeeze(-1)
        return self.fc(x)

# -------------------------
# 5. PyTorch CNN训练
# -------------------------
def train_cnn(x_train, y_train):
    print("\n=== PyTorch CNN 训练 ===")
    x_train, y_train = strict_balance_data(x_train, y_train)

    le = LabelEncoder()
    y_train_encoded = le.fit_transform(y_train)

    scaler = StandardScaler()
    orig_shape = x_train.shape
    x_scaled = scaler.fit_transform(x_train.reshape(-1, x_train.shape[-1])).reshape(orig_shape)

    x_tr, x_val, y_tr, y_val = train_test_split(
        x_scaled, y_train_encoded, test_size=0.2, random_state=42, stratify=y_train_encoded
    )

    x_tr = torch.tensor(x_tr, dtype=torch.float32)
    y_tr = torch.tensor(y_tr, dtype=torch.long)
    x_val = torch.tensor(x_val, dtype=torch.float32)
    y_val = torch.tensor(y_val, dtype=torch.long)

    train_loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=32, shuffle=True)
    val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=32, shuffle=False)

    device = torch.device("cpu")
    model = FallCNN(num_classes=len(le.classes_)).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(100):
        model.train()
        total, correct = 0, 0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

            _, pred = outputs.max(1)
            correct += (pred == batch_y).sum().item()
            total += batch_y.size(0)

        train_acc = correct / total

        # 验证
        model.eval()
        total_v, correct_v = 0, 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                outputs = model(batch_x)
                _, pred = outputs.max(1)
                correct_v += (pred == batch_y).sum().item()
                total_v += batch_y.size(0)

        val_acc = correct_v / total_v

        if epoch % 5 == 0:
            print(f"Epoch {epoch:03d} | Train={train_acc:.4f} | Val={val_acc:.4f}")

    print(f"\n最终验证准确率: {val_acc:.4f}")

    torch.save(model.state_dict(), "../cnn_pytorch_model.pth")
    joblib.dump({'scaler': scaler, 'label_encoder': le, 'input_shape': (50, 3)}, "../cnn_pytorch_info.pkl")
    print("PyTorch CNN 模型保存成功！")
    return model

# -------------------------
# 6. SVM训练
# -------------------------
def train_svm(x_train, y_train):
    from sklearn import svm

    print("\n=== SVM训练 ===")
    x_train, y_train = strict_balance_data(x_train, y_train)

    x_train_flat = x_train.reshape(x_train.shape[0], -1)
    le = LabelEncoder()
    y_train_encoded = le.fit_transform(y_train)

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_train_flat)

    model = svm.SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, class_weight='balanced', random_state=42)
    model.fit(x_scaled, y_train_encoded)

    y_pred = model.predict(x_scaled)

    print("混淆矩阵:\n", confusion_matrix(y_train_encoded, y_pred))
    print("分类报告:\n", classification_report(y_train_encoded, y_pred, target_names=le.classes_))

    joblib.dump({'model': model, 'scaler': scaler, 'label_encoder': le,
                 'input_shape': x_train_flat.shape[1:]}, '../svm_model.pkl')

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

    choice = input("选择训练模型 (1: SVM, 2: CNN): ").strip()
    if choice == "2":
        train_cnn(x_train, y_train)
    else:
        train_svm(x_train, y_train)
