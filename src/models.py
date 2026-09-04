import torch.nn as nn

import config


class BaselineMLP(nn.Module):
    """A simple fully-connected network. No convolutions, no idea it's an image."""

    def __init__(self, num_classes=10, hidden_size=128):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(config.IMAGE_SIZE * config.IMAGE_SIZE, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = self.flatten(x)  # turns (batch, 1, 28, 28) into (batch, 784)
        x = self.relu(self.fc1(x))
        return self.fc2(x)


class LeNet5(nn.Module):
    """LeNet-5 (LeCun et al., 1998), the classic CNN architecture for MNIST.

    Shapes:  1x28x28 -> conv1 (pad 2) 6x28x28 -> pool 6x14x14
             -> conv2 16x10x10 -> pool 16x5x5 -> flatten 400
    """

    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.Conv2d(6, 16, kernel_size=5),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


MODELS = {
    "baseline": BaselineMLP,
    "lenet": LeNet5,
}
