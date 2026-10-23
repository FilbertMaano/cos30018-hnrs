from torch import nn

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


# The segmentation models read a whole canvas (config.CANVAS_HEIGHT x
# config.CANVAS_WIDTH) with one line of handwriting. For every column of pixels
# they answer four questions, so the output is 4 x CANVAS_WIDTH:
#   0  is this column inside a symbol?      (logit)
#   1  does a new symbol start here?        (logit)
#   2  where is the top of the symbol?      (y divided by the canvas height)
#   3  where is the bottom of the symbol?   (y divided by the canvas height)
# train_segmentation.py turns those four rows into one box per symbol.
NUM_OUTPUTS = 4


class ColumnHead(nn.Module):
    """Reads the features of every column with 1D convolutions along the width.

    Deciding where one symbol ends and the next begins needs to see past a
    single column. The dilated convolutions give each column a view of about
    53 pixels, wider than most symbols.

    Shapes:  C x 256 -> 64 x 256 -> 64 x 256 -> 64 x 256 -> 4 x 256
    """

    def __init__(self, in_channels, hidden_size=64):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(in_channels, hidden_size, kernel_size=5, padding=2),
            nn.ReLU(),
            # dilation spaces the kernel out, so it covers more width
            nn.Conv1d(
                hidden_size, hidden_size, kernel_size=9, padding=8, dilation=2
            ),
            nn.ReLU(),
            nn.Conv1d(
                hidden_size, hidden_size, kernel_size=9, padding=16, dilation=4
            ),
            nn.ReLU(),
            nn.Conv1d(hidden_size, NUM_OUTPUTS, kernel_size=1),
        )

    def forward(self, x):
        return self.layers(x)


class SegMLP(nn.Module):
    """A simple fully-connected network. No convolutions, no idea it's an image.

    Every output column can see every pixel of the canvas, but it has to learn
    each symbol position separately.
    """

    def __init__(self, hidden_size=256):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(config.CANVAS_HEIGHT * config.CANVAS_WIDTH, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, NUM_OUTPUTS * config.CANVAS_WIDTH)

    def forward(self, x):
        x = self.flatten(x)  # turns (batch, 1, 64, 256) into (batch, 16384)
        x = self.relu(self.fc1(x))
        return self.fc2(x).view(-1, NUM_OUTPUTS, config.CANVAS_WIDTH)


class SegLeNet(nn.Module):
    """The two convolution and pooling stages of LeNet-5, for segmentation.

    The pooling only shrinks the height, so every column of the canvas keeps
    its own features. The rows are then stacked into channels for the head.

    Shapes:  1x64x256 -> conv1 (pad 2) 6x64x256 -> pool 6x32x256
             -> conv2 (pad 2) 16x32x256 -> pool 16x16x256
             -> stack rows 256x256 -> column head 4x256
    """

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=(2, 1), stride=(2, 1)),
            nn.Conv2d(6, 16, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=(2, 1), stride=(2, 1)),
        )
        self.head = ColumnHead(16 * (config.CANVAS_HEIGHT // 4))

    def forward(self, x):
        x = self.features(x)
        return self.head(x.flatten(1, 2))  # (batch, 16, 16, 256) -> (batch, 256, 256)


class SegResNet(nn.Module):
    """A small ResNet for segmentation, built from the same ResidualBlock.

    The strides are (2, 1), so they halve the height but leave the width
    alone. Without that, the boxes could not be placed to the pixel.

    Shapes:  1x64x256 -> stem 16x32x256 -> stage1 16x32x256
             -> stage2 32x16x256 -> stage3 64x8x256
             -> stack rows 512x256 -> column head 4x256
    """

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=(2, 1), padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(),
        )
        self.stages = nn.Sequential(
            # stage 1, 32x256
            ResidualBlock(16, 16),
            # stage 2, stride (2, 1) halves the height to 16
            ResidualBlock(16, 32, stride=(2, 1)),
            ResidualBlock(32, 32),
            # stage 3, halves it again to 8
            ResidualBlock(32, 64, stride=(2, 1)),
        )
        self.head = ColumnHead(64 * (config.CANVAS_HEIGHT // 8))

    def forward(self, x):
        x = self.stages(self.stem(x))
        return self.head(x.flatten(1, 2))  # (batch, 64, 8, 256) -> (batch, 512, 256)


class SegVGG(nn.Module):
    """A VGG-style CNN for segmentation.

    The same blocks of 3x3 convolutions as VGG, with batch normalisation after
    every convolution and dropout after every block. The pooling only shrinks
    the height, the same as in SegLeNet.

    Shapes:  1x64x256 -> block1 16x16x256 -> block2 32x8x256
             -> block3 64x8x256 -> stack rows 512x256 -> column head 4x256
    """

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            # block 1, pool by 4 so the later blocks work on fewer rows
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(4, 1), stride=(4, 1)),
            nn.Dropout(0.25),
            # block 2
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            nn.Dropout(0.25),
            # block 3
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Dropout(0.25),
        )
        self.head = ColumnHead(64 * (config.CANVAS_HEIGHT // 8))

    def forward(self, x):
        x = self.features(x)
        return self.head(x.flatten(1, 2))  # (batch, 64, 8, 256) -> (batch, 512, 256)


SEGMENTATION_MODELS = {
    "mlp": SegMLP,
    "lenet": SegLeNet,
    "resnet": SegResNet,
    "vgg": SegVGG,
}