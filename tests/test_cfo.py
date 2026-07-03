import os
import re
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import numpy as np

# =====================================================
# 你只需要改的地方（★★★★★）
# =====================================================

# 数据集根目录（包含 train / val / test）
DATASET_NAME = "STFT00_RGB_Split"   # 改成 STFT02_RGB_Dataset / STFT06_RGB_Dataset
DATASET_ROOT = DATASET_NAME

# 模型权重
WEIGHT_PATH = "results/final_model.pth"

# 结果保存总目录
SAVE_ROOT = f"results_freq_offset/{DATASET_NAME}"

BATCH_SIZE = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 测试的 SNR 列表
SNR_LIST = list(range(-18, 22, 2))   # -18, -16, ..., 20

# =====================================================
# 创建结果目录
# =====================================================
os.makedirs(SAVE_ROOT, exist_ok=True)
os.makedirs(os.path.join(SAVE_ROOT, "confusion_matrix"), exist_ok=True)
os.makedirs(os.path.join(SAVE_ROOT, "reports"), exist_ok=True)

# =====================================================
# 数据预处理（和训练保持一致）
# =====================================================
transform = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5],
                         [0.5, 0.5, 0.5])
])

test_dataset = datasets.ImageFolder(
    os.path.join(DATASET_ROOT, "test"),
    transform=transform
)

classes = test_dataset.classes
num_classes = len(classes)

print("Detected classes:", classes)
print("Total test samples:", len(test_dataset))

# =====================================================
# 模型加载（Inception v3）
# =====================================================
model = models.inception_v3(weights=None, aux_logits=True)
model.fc = nn.Linear(model.fc.in_features, num_classes)
model = model.to(DEVICE)

assert os.path.exists(WEIGHT_PATH), f"❌ 权重文件不存在: {WEIGHT_PATH}"
model.load_state_dict(torch.load(WEIGHT_PATH, map_location=DEVICE))
model.eval()

print(f"✅ Model loaded from {WEIGHT_PATH}")

# =====================================================
# 根据文件名筛选 SNR
# 文件名示例：xOFDM_SNR2_rep123.png
# =====================================================
snr_pattern = re.compile(r"SNR(-?\d+)")

def get_loader_for_snr(dataset, snr_value):
    indices = []
    for i, (path, _) in enumerate(dataset.samples):
        match = snr_pattern.search(path)
        if match and int(match.group(1)) == snr_value:
            indices.append(i)

    subset = Subset(dataset, indices)
    return DataLoader(
        subset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

# =====================================================
# 测试循环
# =====================================================
criterion = nn.CrossEntropyLoss()
snr_acc_results = []

for snr in SNR_LIST:
    loader = get_loader_for_snr(test_dataset, snr)

    if len(loader.dataset) == 0:
        print(f"⚠️ SNR={snr} dB 无样本，跳过")
        continue

    all_labels = []
    all_preds = []
    correct = 0
    total = 0
    total_loss = 0.0

    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(inputs)
            if isinstance(outputs, tuple):  # Inception 的 aux 输出
                outputs = outputs[0]

            loss = criterion(outputs, labels)
            _, preds = torch.max(outputs, 1)

            total_loss += loss.item() * inputs.size(0)
            correct += torch.sum(preds == labels)
            total += labels.size(0)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())

    acc = correct.double().item() / total
    avg_loss = total_loss / total
    snr_acc_results.append((snr, acc))

    print(f"✅ [{DATASET_NAME}] SNR={snr} dB | Acc={acc:.4f} | Samples={total}")

    # -----------------------------
    # 混淆矩阵
    # -----------------------------
    cm = confusion_matrix(all_labels, all_preds)

    plt.figure(figsize=(8, 6))
    plt.imshow(cm, cmap="Blues")
    plt.colorbar()
    plt.xticks(range(num_classes), classes, rotation=45)
    plt.yticks(range(num_classes), classes)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()

    plt.savefig(
        os.path.join(SAVE_ROOT, "confusion_matrix", f"cm_snr{snr}.png"),
        dpi=300
    )
    plt.close()

    # -----------------------------
    # 分类报告
    # -----------------------------
    report = classification_report(
        all_labels,
        all_preds,
        target_names=classes,
        digits=4
    )

    with open(
        os.path.join(SAVE_ROOT, "reports", f"report_snr{snr}.txt"),
        "w"
    ) as f:
        f.write(f"Dataset: {DATASET_NAME}\n")
        f.write(f"SNR = {snr} dB\n")
        f.write(f"Accuracy = {acc:.4f}\n")
        f.write(f"Loss = {avg_loss:.4f}\n\n")
        f.write(report)

# =====================================================
# 绘制 SNR–Accuracy 曲线
# =====================================================
if snr_acc_results:
    snr_acc_results.sort(key=lambda x: x[0])
    snrs = [x[0] for x in snr_acc_results]
    accs = [x[1] for x in snr_acc_results]

    plt.figure(figsize=(7, 5))
    plt.plot(snrs, accs, marker="o")
    plt.xlabel("SNR (dB)")
    plt.ylabel("Accuracy")
    plt.grid(alpha=0.4)
    plt.tight_layout()

    plt.savefig(
        os.path.join(SAVE_ROOT, "acc_vs_snr.png"),
        dpi=300
    )
    plt.close()

    np.savez(
        os.path.join(SAVE_ROOT, "acc_vs_snr.npz"),
        snr=snrs,
        acc=accs
    )

    print(f"✅ [{DATASET_NAME}] 测试完成，结果已保存到 {SAVE_ROOT}")
else:
    print("⚠️ 没有任何有效 SNR 结果")
