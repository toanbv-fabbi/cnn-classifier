import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from model import CNN

# ── Config ───────────────────────────────────
BATCH   = 64
EPOCHS  = 5
LR      = 0.001
DEVICE  = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Device: {DEVICE}")

# ── Data ─────────────────────────────────────
transform = transforms.Compose([
    transforms.ToTensor(),              # PIL → tensor [0,1]
    transforms.Normalize((0.1307,), (0.3081,))  # mean, std của MNIST
])

train_data = datasets.MNIST('../data', train=True,  download=True, transform=transform)
test_data  = datasets.MNIST('../data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_data, batch_size=BATCH, shuffle=True)
test_loader  = DataLoader(test_data,  batch_size=BATCH, shuffle=False)

print(f"Train: {len(train_data)} | Test: {len(test_data)}")

# ── Model ─────────────────────────────────────
model     = CNN(num_classes=10).to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
criterion = nn.CrossEntropyLoss()

total_params = sum(p.numel() for p in model.parameters())
print(f"Parameters: {total_params:,}")

# ── Training ──────────────────────────────────
for epoch in range(EPOCHS):
    model.train()
    correct, total, total_loss = 0, 0, 0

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

    print(f"Epoch {epoch+1} | Loss: {total_loss/len(train_loader):.3f} | Train Acc: {correct/total*100:.1f}%")

# ── Evaluation ────────────────────────────────
model.eval()
correct, total = 0, 0
with torch.no_grad():
    for x, y in test_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        correct += (model(x).argmax(1) == y).sum().item()
        total   += y.size(0)

print(f"\nTest Accuracy: {correct/total*100:.1f}%")

# ── Save ──────────────────────────────────────
torch.save(model.state_dict(), '../models/cnn_mnist.pt')
print("Model saved!")