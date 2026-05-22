import torch.nn as nn

class CNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()

        # Block 1: detect edges
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),  # 28×28 → 28×28
            nn.ReLU(),
            nn.MaxPool2d(2)                               # 28×28 → 14×14
        )

        # Block 2: detect shapes
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1), # 14×14 → 14×14
            nn.ReLU(),
            nn.MaxPool2d(2)                               # 14×14 → 7×7
        )

        # Classifier
        self.fc = nn.Sequential(
            nn.Flatten(),                  # 64×7×7 = 3136
            nn.Linear(3136, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.fc(x)
        return x