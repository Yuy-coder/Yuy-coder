import os
import re
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import timm
import numpy as np

# ==========================================================
# 参数
# ==========================================================
data_dir = "STFT_RGB_Split"
model_path = "results_swin_PFMix_FA/best_model.pth"
save_dir = "results_swin_FA_PFMix/snr_confusion"
os.makedirs(save_dir, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================================
# 完全匹配训练时结构的 FA 模块
# ==========================================================
class FrequencyAttention(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(FrequencyAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d((None, 1))  # 对时间维进行平均
        self.fc = nn.Sequential(
            nn.Conv1d(in_channels, in_channels // reduction, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(in_channels // reduction, in_channels, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: [B, C, H, W]
        y = self.avg_pool(x).squeeze(-1)  # [B, C, H]
        y = self.fc(y)                    # [B, C, H]
        y = y.unsqueeze(-1)               # [B, C, H, 1]
        return x * y

# ==========================================================
# 模型定义（与训练时完全一致）
# ==========================================================
class SwinWithFA(nn.Module):
    def __init__(self, num_classes):
        super(SwinWithFA, self).__init__()
        self.model = timm.create_model(
            'swin_base_patch4_window7_224',
            pretrained=False,
            num_classes=num_classes
        )
        self.fa = FrequencyAttention(in_channels=3, reduction=3)

    def forward(self, x):
        x = self.fa(x)
        x = self.model(x)
        return x

# ==========================================================
# 数据集加载
# ==========================================================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5],
                         [0.5, 0.5, 0.5])
])

test_dataset = datasets.ImageFolder(os.path.join(data_dir, "test"), transform=transform)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)
num_classes = len(test_dataset.classes)
print("Detected classes:", test_dataset.classes)
print(f"Total test samples: {len(test_dataset)}")

# ==========================================================
# 模型加载
# ==========================================================
model = SwinWithFA(num_classes=num_classes).to(device)
checkpoint = torch.load(model_path, map_location=device)
model.load_state_dict(checkpoint, strict=True)
model.eval()
print(f"✅ 模型权重成功加载自 {model_path}")

# ==========================================================
# 从路径中提取 SNR
# ==========================================================
def extract_snr_from_path(path):
    match = re.search(r"SNR(-?\d+)", path)
    return int(match.group(1)) if match else None

snr_values = [extract_snr_from_path(p[0]) for p in test_dataset.samples]
unique_snrs = sorted(list(set([s for s in snr_values if s is not None])))
print("Detected SNRs:", unique_snrs)

# ==========================================================
# 按 SNR 测试
# ==========================================================
for snr in unique_snrs:
    indices = [i for i, s in enumerate(snr_values) if s == snr]
    if not indices:
        print(f"⚠️ No samples for SNR={snr}, skipped.")
        continue

    subset = Subset(test_dataset, indices)
    loader = DataLoader(subset, batch_size=32, shuffle=False, num_workers=0)

    all_preds, all_labels = [], []

    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    cm = confusion_matrix(all_labels, all_preds, labels=range(num_classes))
    acc = np.trace(cm) / np.sum(cm)
    print(f"SNR={snr:>3}  Accuracy={acc*100:.2f}%")

    # 混淆矩阵
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap="Blues",
                xticklabels=test_dataset.classes,
                yticklabels=test_dataset.classes)
    plt.title(f"Swin+FA+PFMix Confusion Matrix (SNR={snr}, Acc={acc*100:.2f}%)")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"confusion_SNR{snr}.png"), dpi=300)
    plt.close()

    # 分类报告
    report = classification_report(
        all_labels, all_preds,
        target_names=test_dataset.classes,
        digits=4
    )
    with open(os.path.join(save_dir, f"class_report_SNR{snr}.txt"), "w") as f:
        f.write(f"SNR={snr}  Accuracy={acc*100:.2f}%\n\n")
        f.write(report)

print(f"✅ 所有 SNR 的 Swin+FA+PFMix 测试结果已保存到 {save_dir}")
