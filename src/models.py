import torch.nn as nn

import config


class MLP(nn.Module):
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


class ResidualBlock(nn.Module):
    """Two 3x3 convolutions with a shortcut that skips past them.

    The block only learns what to add to its input, not the whole output.
    """

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        # no bias, because the batch norm straight after already has one
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()

        # the shortcut is added to the output, so it has to be the same shape.
        # an empty Sequential leaves x alone, a 1x1 convolution resizes it
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.shortcut(x))  # the skip connection


class ResNet(nn.Module):
    """A ResNet (He et al., 2016) scaled down to 28x28 images.

    Three stages of two residual blocks, doubling the filters each time. The
    stem is 3x3 instead of the original 7x7, which would shrink 28x28 too far.

    Shapes:  1x28x28 -> stem 16x28x28 -> stage1 16x28x28
             -> stage2 32x14x14 -> stage3 64x7x7 -> pool 64
    """

    def __init__(self, num_classes=10):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(),
        )
        self.stages = nn.Sequential(
            # stage 1, 28x28
            ResidualBlock(16, 16),
            ResidualBlock(16, 16),
            # stage 2, stride 2 halves it to 14x14
            ResidualBlock(16, 32, stride=2),
            ResidualBlock(32, 32),
            # stage 3, halves it again to 7x7
            ResidualBlock(32, 64, stride=2),
            ResidualBlock(64, 64),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.stages(self.stem(x)))


class VGG(nn.Module):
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
    "mlp": MLP,
    "lenet": LeNet5,
    "resnet": ResNet,
    "vgg": VGG,
}
