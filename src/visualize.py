import torch
import matplotlib.pyplot as plt
import numpy as np
from torchvision import datasets, transforms
from model import CNN

# Load model
model = CNN(num_classes=10)
model.load_state_dict(torch.load('../models/cnn_mnist.pt', map_location='cpu'))
model.eval()

# Load test data
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])
test_data = datasets.MNIST('../data', train=False, transform=transform)

# ── Visualize 1: Predictions ──────────────────
fig, axes = plt.subplots(2, 5, figsize=(12, 5))
fig.suptitle('CNN Predictions on MNIST', fontsize=14)

for i, ax in enumerate(axes.flat):
    img, label = test_data[i]
    with torch.no_grad():
        pred = model(img.unsqueeze(0)).argmax(1).item()
    
    ax.imshow(img.squeeze(), cmap='gray')
    color = 'green' if pred == label else 'red'
    ax.set_title(f'True: {label} | Pred: {pred}', color=color)
    ax.axis('off')

plt.tight_layout()
plt.savefig('../models/predictions.png', dpi=100, bbox_inches='tight')
print("Saved predictions.png")

# ── Visualize 2: Conv1 filters ────────────────
filters = model.conv1[0].weight.data  # shape: (32, 1, 3, 3)

fig, axes = plt.subplots(4, 8, figsize=(12, 6))
fig.suptitle('Conv1 Filters — những pattern CNN học được', fontsize=14)

for i, ax in enumerate(axes.flat):
    ax.imshow(filters[i, 0], cmap='RdBu', vmin=-1, vmax=1)
    ax.axis('off')

plt.tight_layout()
plt.savefig('../models/filters.png', dpi=100, bbox_inches='tight')
print("Saved filters.png")
plt.show()