import os
import re
import glob
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from torch.utils.tensorboard import SummaryWriter  # 新增导入

# 自然排序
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
            # print(f"文件: {file} -> 匹配到: '{matched_word}'")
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
            # print(f"⚠️ 文件名中未找到宽高数字，已跳过: {f}")
            continue
        width, height = int(nums[-2]), int(nums[-1])
        file_sizes.append((width, height))
    # print(f"文件夹 '{folder_path}' 中的文件个数: {len(full_paths)}")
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

# 数据加载与处理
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

    for i in range(count):
        nose_seq = np.array(nose_sum[i])[:, 1]
        under_seq = np.array(under_sum[i])[:, 1]
        up_seq = np.array(up_sum[i])[:, 1]

        combined_features = []
        for t in range(50):
            frame_features = [nose_seq[t], under_seq[t], up_seq[t]]
            combined_features.append(frame_features)

        data_sum.append(combined_features)

    data_sum = np.array(data_sum)
    print(f"数据形状: {data_sum.shape}")
    print(f"数据{data_sum[0]}")
    return data_sum, target_duo_ji

def load_data_y(target_duo_ji):
    folder_path = "../nose_keypoints"
    y = get_videos_status(folder_path)
    for key in target_duo_ji:
        y.insert(key, target_duo_ji[key])
    y = ['stand' if label == 'stand' else 'fall' for label in y]
    return y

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
        x = x.transpose(1, 2)
        x = self.conv(x)
        x = self.gap(x).squeeze(-1)
        return self.fc(x)

def train_cnn(x_train, y_train):
    print("\n=== PyTorch CNN 训练 (集成TensorBoard) ===")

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

    # 初始化SummaryWriter
    writer = SummaryWriter(comment='_Fall_Detection_Exp')

    # 记录模型计算图到TensorBoard
    try:
        dummy_input = torch.randn(1, 50, 3).to(device)  # (batch, seq_len, features)
        writer.add_graph(model, dummy_input)
        print("模型计算图已记录到TensorBoard。")
    except Exception as e:
        print(f"记录模型图时出错: {e}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(100):
        model.train()
        total, correct = 0, 0
        running_loss = 0.0

        for batch_idx, (batch_x, batch_y) in enumerate(train_loader):
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, pred = outputs.max(1)
            correct += (pred == batch_y).sum().item()
            total += batch_y.size(0)

        avg_train_loss = running_loss / len(train_loader)
        train_acc = correct / total

        # 记录训练损失和准确率
        writer.add_scalar('Loss/Train', avg_train_loss, epoch)
        writer.add_scalar('Accuracy/Train', train_acc, epoch)

        # 验证阶段
        model.eval()
        total_v, correct_v = 0, 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                outputs = model(batch_x)
                _, pred = outputs.max(1)
                correct_v += (pred == batch_y).sum().item()
                total_v += batch_y.size(0)

        val_acc = correct_v / total_v if total_v > 0 else 0

        # 记录验证准确率
        writer.add_scalar('Accuracy/Validation', val_acc, epoch)

        if epoch % 5 == 0:
            print(f"Epoch {epoch:03d} | Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

    print(f"\n最终验证准确率: {val_acc:.4f}")

    # 关闭SummaryWriter
    writer.close()

    torch.save(model.state_dict(), r"../CNN_Model/cnn_pytorch_model.pth")
    joblib.dump({'scaler': scaler, 'label_encoder': le, 'input_shape': (50, 3)}, r"../CNN_Model/cnn_pytorch_info.pkl")
    print("PyTorch CNN 模型及TensorBoard日志保存成功！")
    return model

# 主程序
if __name__ == '__main__':
    folders_sum = ['../nose_keypoints', '../under_keypoints', '../up_keypoints']

    x_train, target_duo_ji = load_data_x()
    y_train = load_data_y(target_duo_ji)

    print(f"原始数据形状: {x_train.shape}, 样本数量: {len(y_train)}")
    print(f"原始标签分布: {np.unique(y_train, return_counts=True)}")

    train_cnn(x_train, y_train)