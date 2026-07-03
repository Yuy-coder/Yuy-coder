import os
import re
import torch
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import timm
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# ======================
# 参数设置
# ======================
data_dir = "STFT_RGB_Split/test"
model_path = "results_swin_pfmix/best_model.pth"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch_size = 32

# ======================
# 数据预处理
# ======================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5],
                         [0.5, 0.5, 0.5])
])

# ======================
# 加载测试数据集
# ======================
test_dataset = datasets.ImageFolder(data_dir, transform=transform)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

class_names = test_dataset.classes
num_classes = len(class_names)
print("Detected classes:", class_names)
print(f"Total test samples: {len(test_dataset)}")

# ======================
# 构建 Swin 模型
# ======================
model = timm.create_model(
    'swin_base_patch4_window7_224',
    pretrained=False,
    num_classes=num_classes
)
model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()
print(f"✅ Loaded Swin+PFMix model weights from {model_path}")

# ======================
# 辅助函数：从文件名解析 SNR
# ======================
def extract_snr_from_path(path):
    """
    从路径中提取 SNR 值
    支持格式：
      xFBMC_SNR2_rep100.png  ->  2
      xFBMC_SNR-2_rep100.png -> -2
    """
    match = re.search(r"SNR(-?\d+)", path)
    if match:
        return int(match.group(1))
    else:
        return None

# ======================
# 按 SNR 分组进行预测
# ======================
# 收集所有文件的 SNR
snr_groups = {}
for idx, (path, _) in enumerate(test_dataset.samples):
    snr = extract_snr_from_path(path)
    if snr is not None:
        snr_groups.setdefault(snr, []).append(idx)

# 遍历所有 SNR
save_dir = "results_swin_pfmix/snr_confusion"
os.makedirs(save_dir, exist_ok=True)

for snr, indices in sorted(snr_groups.items()):
    if len(indices) == 0:
        print(f"⚠️ No samples for SNR={snr}, skipped.")
        continue

    subset = torch.utils.data.Subset(test_dataset, indices)
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=0)

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # 混淆矩阵
    cm = confusion_matrix(all_labels, all_preds, labels=range(num_classes))
    acc = (all_preds == all_labels).mean() * 100
    print(f"SNR={snr}  Accuracy: {acc:.2f}%  (Samples={len(indices)})")

    # 保存混淆矩阵图
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f"Swin+PFMix Confusion Matrix (SNR={snr}dB)\nAccuracy={acc:.2f}%")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"confusion_SNR{snr}.png"), dpi=300)
    plt.close()

    # 分类报告
    report = classification_report(all_labels, all_preds, target_names=class_names, digits=4)
    with open(os.path.join(save_dir, f"classification_report_SNR{snr}.txt"), "w") as f:
        f.write(f"SNR={snr}  Accuracy={acc:.2f}%\n\n")
        f.write(report)

print(f"✅ 所有 SNR 的 Swin+PFMix 混淆矩阵和分类报告已保存到 {save_dir}/")
