import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
import timm
import matplotlib.pyplot as plt

# ======================
# 参数设置
# ======================
data_dir = "STFT_RGB_Split"
batch_size = 32
num_epochs = 70
learning_rate = 1e-4
alpha = 1.0  # PFMix Beta参数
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

train_dataset = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=transform)
val_dataset = datasets.ImageFolder(os.path.join(data_dir, "val"), transform=transform)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

num_classes = len(train_dataset.classes)
print("Detected classes:", train_dataset.classes)

# ======================
# 定义频域注意力模块
# ======================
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
        return x * y                      # 按频率维加权

# ======================
# 定义带频域注意力的 Swin 模型
# ======================
class SwinWithFA(nn.Module):
    def __init__(self, num_classes):
        super(SwinWithFA, self).__init__()
        self.model = timm.create_model(
            'swin_base_patch4_window7_224',
            pretrained=False,
            num_classes=num_classes
        )
        # 在输入特征阶段添加频域注意力模块
        self.fa = FrequencyAttention(in_channels=3, reduction=3)

    def forward(self, x):
        x = self.fa(x)
        x = self.model(x)
        return x

# ======================
# 模型定义
# ======================
model = SwinWithFA(num_classes=num_classes).to(device)

# ======================
# 损失函数 & 优化器
# ======================
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
scaler = torch.amp.GradScaler('cuda')

# ======================
# PFMix 函数
# ======================
def pfmix_features(x, lam, index):
    B, C, H, W = x.size()
    device = x.device
    cut_rat = torch.sqrt(1. - lam)
    cut_w = (W * cut_rat).long()
    cut_h = (H * cut_rat).long()

    cx = torch.randint(0, W, (1,), device=device)
    cy = torch.randint(0, H, (1,), device=device)

    bbx1 = torch.clamp(cx - cut_w // 2, 0, W)
    bby1 = torch.clamp(cy - cut_h // 2, 0, H)
    bbx2 = torch.clamp(cx + cut_w // 2, 0, W)
    bby2 = torch.clamp(cy + cut_h // 2, 0, H)

    x[:, :, bby1:bby2, bbx1:bbx2] = x[index, :, bby1:bby2, bbx1:bbx2]
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))
    return x, lam

# ======================
# 保存结果文件夹
# ======================
save_dir = "results_swin_PFMix_FA"
os.makedirs(save_dir, exist_ok=True)

# ======================
# 存储训练过程
# ======================
train_losses, val_losses = [], []
train_accs, val_accs = [], []
best_val_loss = float("inf")

# ======================
# 训练和验证循环
# ======================
for epoch in range(num_epochs):
    model.train()
    running_loss, running_corrects = 0.0, 0

    for inputs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()

        # === PFMix 数据增强 ===
        lam = torch.distributions.Beta(alpha, alpha).sample().to(device)
        index = torch.randperm(inputs.size(0)).to(device)
        mixed_inputs, lam = pfmix_features(inputs.clone(), lam, index)
        labels_a, labels_b = labels, labels[index]

        with torch.amp.autocast('cuda'):
            outputs = model(mixed_inputs)
            loss = lam * criterion(outputs, labels_a) + (1 - lam) * criterion(outputs, labels_b)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        _, preds = torch.max(outputs, 1)
        running_loss += loss.item() * inputs.size(0)
        running_corrects += torch.sum(preds == labels.data)

    epoch_loss = running_loss / len(train_dataset)
    epoch_acc = running_corrects.double() / len(train_dataset)

    # === 验证 ===
    model.eval()
    val_loss, val_corrects = 0.0, 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            _, preds = torch.max(outputs, 1)
            val_loss += loss.item() * inputs.size(0)
            val_corrects += torch.sum(preds == labels.data)

    val_loss /= len(val_dataset)
    val_acc = val_corrects.double() / len(val_dataset)

    train_losses.append(epoch_loss)
    val_losses.append(val_loss)
    train_accs.append(epoch_acc.item())
    val_accs.append(val_acc.item())

    print(f"Epoch {epoch+1}/{num_epochs} | "
          f"Train Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f} | "
          f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), f"{save_dir}/best_model.pth")
        print("✅ Saved new best Swin+PFMix+FA model")

# ======================
# 保存最终模型
# ======================
torch.save(model.state_dict(), f"{save_dir}/final_model.pth")
print(f"✅ 训练完成，最终模型保存在 {save_dir}/final_model.pth")

# ======================
# 绘制曲线
# ======================
plt.figure()
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Val Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.title("Swin+PFMix+FA Loss Curve")
plt.savefig(f"{save_dir}/loss_curve.png", dpi=300)
plt.close()

plt.figure()
plt.plot(train_accs, label="Train Acc")
plt.plot(val_accs, label="Val Acc")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.title("Swin+PFMix+FA Accuracy Curve")
plt.savefig(f"{save_dir}/acc_curve.png", dpi=300)
plt.close()

print(f"✅ 所有结果已保存至 {save_dir}/")
