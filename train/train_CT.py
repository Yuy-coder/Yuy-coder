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
num_epochs = 50
learning_rate = 1e-4
alpha = 1.0  # PFMix 参数
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ======================
# 数据预处理
# ======================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

train_dataset = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=transform)
val_dataset   = datasets.ImageFolder(os.path.join(data_dir, "val"), transform=transform)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

num_classes = len(train_dataset.classes)
print("Detected classes:", train_dataset.classes)

# ======================
# PFMix 函数
# ======================
def pfmix_features(x, lam, index):
    """ 对输入 x 进行 Patch Feature Mix（PFMix） """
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
# 通用训练函数（支持任意模型）
# ======================
def train_with_pfmix(model_name, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    print(f"\n🚀 Training {model_name} + PFMix ... Results will be saved in {save_dir}")

    # 创建模型
    model = timm.create_model(
        model_name,
        pretrained=False,      # 不加载预训练权重
        num_classes=num_classes
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda')

    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    best_val_loss = float("inf")

    for epoch in range(num_epochs):
        # ======== 训练 ========
        model.train()
        running_loss, running_corrects = 0.0, 0

        for inputs, labels in tqdm(train_loader, desc=f"[{model_name}] Epoch {epoch+1}/{num_epochs}"):
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()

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

        train_losses.append(epoch_loss)
        val_losses.append(val_loss)
        train_accs.append(epoch_acc.item())
        val_accs.append(val_acc.item())

        print(f"[{model_name}] Epoch {epoch+1}/{num_epochs} "
              f"Train Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

        # ======== 保存最佳模型 ========
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(save_dir, "best_model.pth"))
            print(f"✅ Saved new best model in {save_dir}")

    # ======== 保存最终模型 ========
    torch.save(model.state_dict(), os.path.join(save_dir, "final_model.pth"))
    print(f"✅ 训练完成，最终模型已保存到 {save_dir}/final_model.pth")

    # ======== 绘制曲线 ========
    plt.figure()
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.legend()
    plt.title(f"Loss Curve ({model_name})")
    plt.savefig(os.path.join(save_dir, "loss_curve.png"), dpi=300)
    plt.close()

    plt.figure()
    plt.plot(train_accs, label="Train Acc")
    plt.plot(val_accs, label="Val Acc")
    plt.legend()
    plt.title(f"Accuracy Curve ({model_name})")
    plt.savefig(os.path.join(save_dir, "acc_curve.png"), dpi=300)
    plt.close()


# ======================
# 启动训练（两个模型）
# ======================
if __name__ == "__main__":
    train_with_pfmix("coatnet_0_rw_224", "results_coatnet_pfmix")
    train_with_pfmix("convit_tiny", "results_convit_pfmix")
