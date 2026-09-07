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


class SimpleCNN(nn.Module):
    """A modern CNN that uses 3x3 kernels, max pooling and dropout in place
    of LeNet's 5x5 kernels and average pooling. The reference reports 99.19%
    test accuracy.

    Shapes:  1x28x28 -> conv1 32x26x26 -> pool 32x13x13
             -> conv2 64x11x11 -> pool 64x5x5 -> flatten 1600
    """

    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(64 * 5 * 5, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class DeepCNN(nn.Module):
    """A VGG-style CNN (Simonyan and Zisserman, 2015) scaled down to 28x28.

    Stacks 3x3 convolutions into blocks and doubles the filters after each
    pool. Batch normalisation follows every convolution, dropout every block.

    Shapes:  1x28x28 -> block1 32x14x14 -> block2 64x7x7
             -> block3 128x3x3 -> flatten 1152
    """

    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            # block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(0.25),
            # block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(0.25),
            # block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(0.25),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 3 * 3, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


MODELS = {
    "baseline": BaselineMLP,
    "lenet": LeNet5,
    "simple_cnn": SimpleCNN,
    "deep_cnn": DeepCNN,
}
