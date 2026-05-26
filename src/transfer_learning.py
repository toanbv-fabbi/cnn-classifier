import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Device: {DEVICE}")

# ── Data — CIFAR10 (ảnh màu 32×32, 10 classes) ──
transform_train = transforms.Compose([
    transforms.Resize(224),
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(224, padding=8),              # augmentation thêm cho fine-tuning
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])
transform_test = transforms.Compose([
    transforms.Resize(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

print("Loading CIFAR10...")
train_data = datasets.CIFAR10('../data', train=True,  download=True, transform=transform_train)
test_data  = datasets.CIFAR10('../data', train=False, download=True, transform=transform_test)

train_subset = torch.utils.data.Subset(train_data, range(2000))
test_subset  = torch.utils.data.Subset(test_data,  range(500))

train_loader = DataLoader(train_subset, batch_size=32, shuffle=True)
test_loader  = DataLoader(test_subset,  batch_size=32, shuffle=False)

CLASSES = ['plane','car','bird','cat','deer','dog','frog','horse','ship','truck']
print(f"Train: {len(train_subset)} | Test: {len(test_subset)}")

# ── Model — ResNet18 pretrained ───────────────
model = models.resnet18(weights='IMAGENET1K_V1')

# Freeze tất cả layers trước
for param in model.parameters():
    param.requires_grad = False

# Thay classifier head
model.fc = nn.Linear(512, 10)

# Unfreeze layer3 và layer4 để fine-tune — giữ layer1/layer2 frozen
for param in model.layer3.parameters():
    param.requires_grad = True
for param in model.layer4.parameters():
    param.requires_grad = True

model = model.to(DEVICE)

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total     = sum(p.numel() for p in model.parameters())
print(f"Trainable: {trainable:,} / Total: {total:,}")

# ── Optimizer — dùng learning rate khác nhau cho backbone vs head ──
# Backbone (layer3, layer4) dùng LR nhỏ để không phá vỡ pretrained weights
# Head (fc) dùng LR lớn hơn vì train từ đầu
optimizer = torch.optim.Adam([
    {'params': model.layer3.parameters(), 'lr': 1e-4},
    {'params': model.layer4.parameters(), 'lr': 1e-4},
    {'params': model.fc.parameters(),     'lr': 1e-3},
])

# Giảm LR sau mỗi 3 epoch
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)

criterion = nn.CrossEntropyLoss()

# ── Training ──────────────────────────────────
for epoch in range(10):
    model.train()
    correct, total_loss, total = 0, 0, 0

    for x, y in train_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        logits = model(x)
        loss   = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        correct    += (logits.argmax(1) == y).sum().item()
        total      += y.size(0)

    scheduler.step()
    print(f"Epoch {epoch+1:2d} | Loss: {total_loss/len(train_loader):.3f} | Train Acc: {correct/total*100:.1f}%")

# ── Evaluation ────────────────────────────────
model.eval()
correct, total = 0, 0
with torch.no_grad():
    for x, y in test_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        correct += (model(x).argmax(1) == y).sum().item()
        total   += y.size(0)

print(f"\nTest Accuracy: {correct/total*100:.1f}%")
torch.save(model.state_dict(), '../models/resnet_cifar.pt')
print("Model saved!")
