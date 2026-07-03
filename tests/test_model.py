import os
import re
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import timm

# ======================
# 参数设置
# ======================
model_name = "vgg16"   # ✅ 修改此处：vit / vgg16 / resnet50 / googlenet / densenet121 / swin_base_patch4_window7_224
data_dir = "STFT_RGB_Split"
batch_size = 32
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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
num_classes = len(classes)
print("Detected classes:", classes)
print("Total test samples:", len(test_dataset))

# ======================
# 模型创建函数
# ======================
def create_model(model_name, num_classes):
    if model_name == "vit":
        model = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=num_classes)
    elif model_name == "vgg16":
        model = models.vgg16(weights=None)
        model.classifier[6] = nn.Linear(4096, num_classes)
    elif model_name == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == "googlenet":
        model = models.googlenet(weights=None, aux_logits=False)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == "densenet121":
        model = models.densenet121(weights=None)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    elif model_name == "swin_base_patch4_window7_224":
        model = timm.create_model("swin_base_patch4_window7_224", pretrained=False, num_classes=num_classes)
    else:
        raise ValueError(f"❌ 未知模型: {model_name}")
    return model

# ======================
# 加载模型权重
# ======================
save_dir = f"results_{model_name}"
os.makedirs(f"{save_dir}/snr_confusion", exist_ok=True)

model = create_model(model_name, num_classes).to(device)
weight_path = f"{save_dir}/final_model.pth"

model.load_state_dict(torch.load(weight_path, map_location=device))
model.eval()
print(f"✅ Loaded {model_name.upper()} model weights from {weight_path}")

criterion = nn.CrossEntropyLoss()

# ======================
# 根据文件名识别 SNR
# ======================
def get_loader_for_snr(dataset, snr_value):
    """匹配文件名中包含 SNR±X 的样本"""
    pattern = re.compile(rf"SNR{snr_value}\b|SNR{snr_value}_|SNR{snr_value}\.")
    indices = [i for i, (path, _) in enumerate(dataset.samples) if pattern.search(os.path.basename(path))]
    subset = Subset(dataset, indices)
    return DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=0)

# ======================
# 循环测试不同 SNR
# ======================
snr_list = list(range(-18, 22, 2))
snr_acc = []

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

    test_loss /= len(loader.dataset)
    test_acc = test_corrects.double() / len(loader.dataset)
    snr_acc.append((snr, test_acc.item()))

    print(f"✅ SNR={snr} dB | Loss={test_loss:.4f} | Acc={test_acc:.4f}")

    # 混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=classes, yticklabels=classes)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"Confusion Matrix ({model_name.upper()} SNR={snr} dB)")
    plt.savefig(f"{save_dir}/snr_confusion/cm_snr{snr}.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 分类报告
    report = classification_report(all_labels, all_preds, target_names=classes, digits=4)
    with open(f"{save_dir}/snr_confusion/report_snr{snr}.txt", "w") as f:
        f.write(f"{model_name.upper()} - SNR={snr} dB\n")
        f.write(f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}\n\n")
        f.write(report)

# ======================
# 绘制随 SNR 变化的准确率曲线
# ======================
if snr_acc:
    snr_vals, acc_vals = zip(*snr_acc)
    plt.figure(figsize=(8, 5))
    plt.plot(snr_vals, [a * 100 for a in acc_vals], marker="o", color="b")
    plt.xlabel("SNR (dB)")
    plt.ylabel("Accuracy (%)")
    plt.title(f"{model_name.upper()} Accuracy vs SNR")
    plt.grid(True)
    plt.savefig(f"{save_dir}/accuracy_vs_snr.png", dpi=300)
    plt.close()

print(f"✅ 所有 SNR 的混淆矩阵和准确率曲线已保存到 {save_dir}/snr_confusion/")
