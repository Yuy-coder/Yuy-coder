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
data_dir = "STFT_RGB_Split"   # 数据集路径（train/val/test 结构）
batch_size = 32
num_epochs = 70
learning_rate = 1e-4
alpha = 1.0    # PFMix 参数（Beta 分布）
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ======================
# 数据预处理
# ======================
transform = transforms.Compose([
    transforms.Resize((224, 224)),   # Swin Transformer 推荐 224x224
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5],
                         [0.5, 0.5, 0.5])
])

train_dataset = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=transform)
val_dataset   = datasets.ImageFolder(os.path.join(data_dir, "val"), transform=transform)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

num_classes = len(train_dataset.classes)
print("Detected classes:", train_dataset.classes)

# ======================
# 模型定义（Swin Transformer，无预训练）
# ======================
model = timm.create_model(
    'swin_base_patch4_window7_224',
    pretrained=False,
    num_classes=num_classes
)
model = model.to(device)

# ======================
# 损失函数 & 优化器 & 调度器
# ======================
# ✅ 使用 Label Smoothing
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)

# ✅ 使用 Cosine LR 调度
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

# ✅ 新API for AMP
scaler = torch.amp.GradScaler('cuda')

# ======================
# PFMix 函数
# ======================
def pfmix_features(x, lam, index):
    """
    对输入 x 进行 Patch Feature Mix（PFMix）
    x: [B, C, H, W]
    lam: mix 系数（浮点）
    index: shuffle 的样本索引
    """
    B, C, H, W = x.size()
    device = x.device

    cut_rat = torch.sqrt(1. - lam)
    cut_w = (W * cut_rat).type(torch.long)
    cut_h = (H * cut_rat).type(torch.long)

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
os.makedirs("results_swin_PM", exist_ok=True)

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
    # ======== 训练 ========
    model.train()
    running_loss, running_corrects = 0.0, 0

    for inputs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()

        # ======== PFMix 数据增强 ========
        lam = torch.distributions.Beta(alpha, alpha).sample().to(device)
        index = torch.randperm(inputs.size(0)).to(device)
        mixed_inputs, lam = pfmix_features(inputs.clone(), lam, index)
        labels_a, labels_b = labels, labels[index]

        # ======== 前向 + 混合损失 ========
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

    # ======== 调整学习率（Cosine）
    scheduler.step()

    # ======== 验证 ========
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

    val_loss = val_loss / len(val_dataset)
    val_acc = val_corrects.double() / len(val_dataset)

    # ======== 记录结果 ========
    train_losses.append(epoch_loss)
    val_losses.append(val_loss)
    train_accs.append(epoch_acc.item())
    val_accs.append(val_acc.item())

    print(f"Epoch {epoch+1}/{num_epochs} "
          f"Train Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f} "
          f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} "
          f"LR: {scheduler.get_last_lr()[0]:.6f}")

    # ======== 保存最佳模型 ========
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), "results_swin_PM/best_model.pth")
        print("✅ Saved new best Swin+PFMix+Cosine+LS model")

# ======================
# 保存最终模型
# ======================
torch.save(model.state_dict(), "results_swin_PM/final_model.pth")
print("✅ 训练完成，最终 Swin+PFMix+Cosine+LS 模型已保存到 results_swin_PM/final_model.pth")

# ======================
# 保存 loss/acc 历史数据
# ======================
torch.save({
    "train_losses": train_losses,
    "val_losses": val_losses,
    "train_accs": train_accs,
    "val_accs": val_accs
}, "results_swin_PM/train_history.pth")

# ======================
# 绘制曲线并保存
# ======================

# --- Train Loss 曲线 ---
plt.figure()
plt.plot(train_losses, label="Train Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Train Loss Curve (Swin+PFMix+Cosine+LS)")
plt.legend()
plt.savefig("results_swin_PM/train_loss_curve.png", dpi=300)
plt.close()

# --- Val Loss 曲线 ---
plt.figure()
plt.plot(val_losses, label="Val Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Validation Loss Curve (Swin+PFMix+Cosine+LS)")
plt.legend()
plt.savefig("results_swin_PM/val_loss_curve.png", dpi=300)
plt.close()

# --- Accuracy 曲线 ---
plt.figure()
plt.plot(train_accs, label="Train Acc")
plt.plot(val_accs, label="Val Acc")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Accuracy Curve (Swin+PFMix+Cosine+LS)")
plt.legend()
plt.savefig("results_swin_PM/acc_curve.png", dpi=300)
plt.close()

print("✅ Swin+PFMix+Cosine+LabelSmoothing 训练/验证曲线已保存到 results_swin_PM 文件夹")
