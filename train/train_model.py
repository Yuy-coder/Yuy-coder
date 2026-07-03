import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from tqdm import tqdm
import matplotlib.pyplot as plt
import timm

# ======================
# 命令行参数
# ======================
parser = argparse.ArgumentParser()
parser.add_argument("--model", type=str, default="resnet50",
                    choices=["vit", "vgg16", "resnet50", "googlenet", "densenet121"],
                    help="选择要训练的模型")
parser.add_argument("--epochs", type=int, default=50)
args = parser.parse_args()

model_name = args.model
num_epochs = args.epochs

# ======================
# 参数设置
# ======================
data_dir = "STFT_RGB_Split"
batch_size = 32
learning_rate = 1e-4
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"\n🚀 开始训练模型：{model_name.upper()} | Epochs: {num_epochs}\n")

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
val_dataset   = datasets.ImageFolder(os.path.join(data_dir, "val"), transform=transform)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

num_classes = len(train_dataset.classes)
print("Detected classes:", train_dataset.classes)

# ======================
# 创建模型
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
    else:
        raise ValueError(f"❌ 未知模型: {model_name}")
    return model

model = create_model(model_name, num_classes).to(device)

# ======================
# 损失函数 & 优化器
# ======================
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
scaler = torch.amp.GradScaler('cuda')

# ======================
# 文件夹设置
# ======================
save_dir = f"results_{model_name}"
os.makedirs(save_dir, exist_ok=True)

# ======================
# 存储训练过程
# ======================
train_losses, val_losses = [], []
train_accs, val_accs = [], []
best_val_loss = float("inf")

# ======================
# 训练循环
# ======================
for epoch in range(num_epochs):
    # -------- 训练 --------
    model.train()
    running_loss, running_corrects = 0.0, 0

    for inputs, labels in tqdm(train_loader, desc=f"[{model_name}] Epoch {epoch+1}/{num_epochs}"):
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()

        with torch.amp.autocast('cuda'):
            outputs = model(inputs)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        _, preds = torch.max(outputs, 1)
        running_loss += loss.item() * inputs.size(0)
        running_corrects += torch.sum(preds == labels.data)

    epoch_loss = running_loss / len(train_dataset)
    epoch_acc = running_corrects.double() / len(train_dataset)

    # -------- 验证 --------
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

    # -------- 记录结果 --------
    train_losses.append(epoch_loss)
    val_losses.append(val_loss)
    train_accs.append(epoch_acc.item())
    val_accs.append(val_acc.item())

    print(f"Epoch {epoch+1}/{num_epochs} | "
          f"Train Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f} | "
          f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

    # -------- 保存最佳模型 --------
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), f"{save_dir}/best_model.pth")
        print("✅ Saved new best model")

# ======================
# 保存最终模型
# ======================
torch.save(model.state_dict(), f"{save_dir}/final_model.pth")
print(f"✅ 训练完成，最终模型已保存到 {save_dir}/final_model.pth")

# ======================
# 保存曲线
# ======================
torch.save({
    "train_losses": train_losses,
    "val_losses": val_losses,
    "train_accs": train_accs,
    "val_accs": val_accs
}, f"{save_dir}/train_history.pth")

# 绘制曲线
plt.figure()
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Val Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.title(f"{model_name.upper()} Loss Curve")
plt.savefig(f"{save_dir}/loss_curve.png", dpi=300)
plt.close()

plt.figure()
plt.plot(train_accs, label="Train Acc")
plt.plot(val_accs, label="Val Acc")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.title(f"{model_name.upper()} Accuracy Curve")
plt.savefig(f"{save_dir}/acc_curve.png", dpi=300)
plt.close()

print(f"✅ Loss/Acc 曲线已保存到 {save_dir}/")
