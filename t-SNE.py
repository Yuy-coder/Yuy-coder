import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from torchvision import datasets, transforms, models
from sklearn.manifold import TSNE
from tqdm import tqdm

# ======================
# 参数设置
# ======================
data_dir = "STFT_RGB_Split"
model_path = "results/best_model.pth"
save_dir = "results"
os.makedirs(save_dir, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ======================
# 数据预处理
# ======================
transform = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5],
                         [0.5, 0.5, 0.5])
])

test_dataset = datasets.ImageFolder(os.path.join(data_dir, "test"), transform=transform)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=32, shuffle=False)
num_classes = len(test_dataset.classes)
print("Detected classes:", test_dataset.classes)

# 去掉类别名前缀 "x"
class_labels = [c[1:] if c.startswith("x") else c for c in test_dataset.classes]

# ======================
# 模型加载
# ======================
model = models.inception_v3(weights=None, aux_logits=False)
model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
model.load_state_dict(torch.load(model_path, map_location=device), strict=False)
model = model.to(device)
model.eval()
print(f"✅ Model loaded from {model_path}")

# ======================
# 提取 InceptionV3 倒数第二层特征
# ======================
def get_features(x):
    with torch.no_grad():
        x = model.Conv2d_1a_3x3(x)
        x = model.Conv2d_2a_3x3(x)
        x = model.Conv2d_2b_3x3(x)
        x = model.maxpool1(x)
        x = model.Conv2d_3b_1x1(x)
        x = model.Conv2d_4a_3x3(x)
        x = model.maxpool2(x)
        x = model.Mixed_5b(x)
        x = model.Mixed_5c(x)
        x = model.Mixed_5d(x)
        x = model.Mixed_6a(x)
        x = model.Mixed_6b(x)
        x = model.Mixed_6c(x)
        x = model.Mixed_6d(x)
        x = model.Mixed_6e(x)
        x = model.Mixed_7a(x)
        x = model.Mixed_7b(x)
        x = model.Mixed_7c(x)
        x = model.avgpool(x)
        x = torch.flatten(x, 1)
    return x  # shape [B, 2048]

features_list, labels_list = [], []
with torch.no_grad():
    for inputs, labels in tqdm(test_loader, desc="Extracting features"):
        inputs = inputs.to(device)
        feats = get_features(inputs)
        features_list.append(feats.cpu())
        labels_list.append(labels)

features = torch.cat(features_list).numpy()
labels = torch.cat(labels_list).numpy()
print(f"✅ Extracted features: {features.shape}")

# ======================
# T-SNE 降维
# ======================
print("🌀 Running T-SNE...")
tsne = TSNE(n_components=2, perplexity=40, max_iter=1000, random_state=42)
features_2d = tsne.fit_transform(features)
print("✅ T-SNE completed")

# ======================
# 绘制 T-SNE 散点图（中文宋体坐标轴，高分辨率 PNG）
# ======================
# ======================
# 绘制 T-SNE 散点图（支持中文，放大坐标轴字体，图例右上角）
# ======================

plt.figure(figsize=(10, 8))

# === 字体设置（自动 fallback） ===
# 若系统没有微软雅黑，将自动使用 DejaVu Sans
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# === 散点图 ===
for i, label in enumerate(class_labels):
    idx = labels == i
    plt.scatter(features_2d[idx, 0], features_2d[idx, 1],
                label=label, s=30, alpha=0.75)

# === 坐标轴标签（中文可显示） ===
plt.xlabel("特征维度 1", fontsize=26, fontweight='bold')
plt.ylabel("特征维度 2", fontsize=26, fontweight='bold')

# === 坐标刻度字体加大 ===
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)

# === 图例：放到右上角 ===
plt.legend(fontsize=16, loc="upper right")

plt.tight_layout()

# === 保存高分辨率 PNG ===
save_path = os.path.join(save_dir, "tSNE_Inception.png")
plt.savefig(save_path, dpi=600, bbox_inches='tight', format='png')
plt.close()

print(f"✅ T-SNE 图已保存至 {save_path}")
