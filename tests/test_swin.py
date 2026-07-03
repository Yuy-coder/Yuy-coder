import os
import re
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import timm

# ======================
# 参数设置
# ======================
data_dir = "STFT_RGB_Split"
batch_size = 32
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
weight_path = "results_swin/best_model.pth"

# ======================
# 数据预处理
# ======================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5],
                         [0.5, 0.5, 0.5])
])

test_dataset = datasets.ImageFolder(os.path.join(data_dir, "test"), transform=transform)
classes = test_dataset.classes
print("Detected classes:", classes)
print(f"Total test samples: {len(test_dataset)}")

# ======================
# 模型加载
# ======================
num_classes = len(classes)
model = timm.create_model(
    'swin_base_patch4_window7_224',
    pretrained=False,
    num_classes=num_classes
)
model.load_state_dict(torch.load(weight_path, map_location=device))
model = model.to(device)
model.eval()
print(f"✅ Loaded Swin Transformer model weights from {weight_path}")

# ======================
# 函数：根据 SNR 过滤 DataLoader（支持负数，修正 _rep 格式）
# ======================
def get_loader_for_snr(dataset, snr_value):
    pattern = re.compile(rf"SNR{snr_value}_rep")  # ✅ 关键改动
    indices = [i for i, (path, _) in enumerate(dataset.samples) if pattern.search(path)]
    subset = Subset(dataset, indices)
    return DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=0)

# ======================
# SNR 列表
# ======================
snr_list = [-18, -16, -14, -12, -10, -8, -6, -4, -2,
             0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20]

# ======================
# 输出目录
# ======================
os.makedirs("results_swin/snr_confusion", exist_ok=True)

criterion = nn.CrossEntropyLoss()

# ======================
# 按 SNR 测试
# ======================
for snr in snr_list:
    loader = get_loader_for_snr(test_dataset, snr)
    if len(loader.dataset) == 0:
        print(f"⚠️ No samples for SNR={snr}, skipped.")
        continue

    test_loss, test_corrects = 0.0, 0
    all_labels, all_preds = [], []

    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            _, preds = torch.max(outputs, 1)

            test_loss += loss.item() * inputs.size(0)
            test_corrects += torch.sum(preds == labels.data)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())

    test_loss = test_loss / len(loader.dataset)
    test_acc = test_corrects.double() / len(loader.dataset)

    print(f"\n✅ SNR={snr} dB | Loss: {test_loss:.4f} | Acc: {test_acc:.4f}")

    # 混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=classes, yticklabels=classes)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"Swin Confusion Matrix (SNR={snr} dB)")
    plt.savefig(f"results_swin/snr_confusion/cm_snr{snr}.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 分类报告
    report = classification_report(all_labels, all_preds, target_names=classes, digits=4)
    with open(f"results_swin/snr_confusion/report_snr{snr}.txt", "w") as f:
        f.write(f"SNR={snr} dB\n")
        f.write(f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}\n\n")
        f.write(report)

print("✅ 所有 SNR 的 Swin Transformer 混淆矩阵和分类报告已保存到 results_swin/snr_confusion/")
