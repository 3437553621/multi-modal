import os

import numpy as np
from sklearn.model_selection import StratifiedKFold

# 1. 配置路径
root = r"MMC\train_2k"  # 你的数据集路径
source_label_file = "train_labels.txt"  # 原始总标签文件
output_dir = os.path.join(root, "folds_split")  # 存放划分结果的文件夹

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 2. 读取所有数据
files = []
labels = []
with open(os.path.join(root, source_label_file), "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) == 2:
            files.append(parts[0])
            labels.append(int(parts[1]))

files = np.array(files)
labels = np.array(labels)

# 3. 使用 StratifiedKFold
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=2025)

print(f"总数据量: {len(files)}")

for fold_idx, (train_idx, val_idx) in enumerate(skf.split(files, labels)):
    x_train, y_train = files[train_idx], labels[train_idx]
    x_val, y_val = files[val_idx], labels[val_idx]

    train_file = os.path.join(output_dir, f"train_fold{fold_idx}.txt")
    val_file = os.path.join(output_dir, f"val_fold{fold_idx}.txt")

    with open(train_file, "w", encoding="utf-8") as f:
        for name, label in zip(x_train, y_train):
            f.write(f"{name} {label}\n")

    with open(val_file, "w", encoding="utf-8") as f:
        for name, label in zip(x_val, y_val):
            f.write(f"{name} {label}\n")

    print(f"Fold {fold_idx}: 训练集 {len(x_train)} 条, 验证集 {len(x_val)} 条")
