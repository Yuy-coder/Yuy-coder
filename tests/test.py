import os
import re
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# ======================
# 参数设置
# ======================
data_dir = "STFT_RGB_Split"
batch_size = 32
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ======================
# 数据预处理
# ======================
transform = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

test_dataset = datasets.ImageFolder(os.path.join(data_dir, "test"), transform=transform)
classes = test_dataset.classes
num_classes = len(classes)
print("Detected classes:", classes)
print(f"Total test samples: {len(test_dataset)}")

# ======================
# 模型加载（要和训练时完全一致）
# ======================
model = models.inception_v3(weights=None, aux_logits=True)
model.fc = nn.Linear(model.fc.in_features, num_classes)   # ✅ 和训练一致
model = model.to(device)

weight_path = "results/final_model.pth"
assert os.path.exists(weight_path), f"❌ 模型权重 {weight_path} 不存在！"
model.load_state_dict(torch.load(weight_path, map_location=device))
model.eval()
print(f"✅ Loaded model weights from {weight_path}")

# ======================
# 函数：根据 SNR 过滤 DataLoader
# 文件名格式: xFBMC_SNR2_rep320.png
# ======================
snr_pattern = re.compile(r"SNR(-?\d+)")  # 匹配SNR，支持负数

def get_loader_for_snr(dataset, snr_value):
    indices = []
    for i, (path, _) in enumerate(dataset.samples):
        match = snr_pattern.search(path)
        if match:
            file_snr = int(match.group(1))
            if file_snr == snr_value:
                indices.append(i)
    subset = Subset(dataset, indices)
    return DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=0)

# ======================
# SNR 测试循环
# ======================
snr_list = list(range(-18, 22, 2))  # -18, -16, ..., 20
os.makedirs("results/snr_confusion", exist_ok=True)

criterion = nn.CrossEntropyLoss()
snr_accs = []

for snr in snr_list:
    loader = get_loader_for_snr(test_dataset, snr)
    if len(loader.dataset) == 0:
        print(f"⚠️ No samples for SNR={snr}, skipped.")
        continue

    all_labels, all_preds = [], []
    test_loss, test_corrects = 0.0, 0

    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            if isinstance(outputs, tuple):
                outputs = outputs[0]

            loss = criterion(outputs, labels)
            _, preds = torch.max(outputs, 1)

            test_loss += loss.item() * inputs.size(0)
            test_corrects += torch.sum(preds == labels.data)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())

    test_loss /= len(loader.dataset)
    test_acc = test_corrects.double() / len(loader.dataset)
    snr_accs.append((snr, test_acc.item()))

    print(f"\n✅ SNR={snr} dB | Loss: {test_loss:.4f} | Acc: {test_acc:.4f} | Samples={len(loader.dataset)}")

    # 混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"Confusion Matrix (SNR={snr} dB)")
    plt.tight_layout()
    plt.savefig(f"results/snr_confusion/cm_snr{snr}.png", dpi=300)
    plt.close()

    # 分类报告
    report = classification_report(all_labels, all_preds, target_names=classes, digits=4)
    with open(f"results/snr_confusion/report_snr{snr}.txt", "w") as f:
        f.write(f"SNR={snr} dB\n")
        f.write(f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}\n\n")
        f.write(report)

# ======================
# 绘制 SNR vs Accuracy 曲线
# ======================
if snr_accs:
    snr_accs = sorted(snr_accs, key=lambda x: x[0])
    snrs = [x[0] for x in snr_accs]
    accs = [x[1] for x in snr_accs]

    plt.figure(figsize=(8, 5))
    plt.plot(snrs, accs, marker="o", linestyle="-")
    plt.xlabel("SNR (dB)")
    plt.ylabel("Accuracy")
    plt.title("Accuracy vs SNR")
    plt.grid(alpha=0.4)
    plt.tight_layout()
    plt.savefig("results/acc_vs_snr.png", dpi=300)
    plt.close()
    print("✅ Accuracy vs SNR 曲线已保存到 results/acc_vs_snr.png")

    np.savez("results/acc_vs_snr.npz", snr=snrs, acc=accs)
    print("✅ 数值结果已保存到 results/acc_vs_snr.npz")
else:
    print("⚠️ 没有检测到任何 SNR 样本，未绘制曲线。")
