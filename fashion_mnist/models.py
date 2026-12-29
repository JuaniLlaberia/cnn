import torch
from torch import nn

def conv3x3(in_channels: int, out_channels: int) -> nn.Conv2d:
    """
    3x3 convolution that keeps the spatial size.
    """
    return nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)

class BaselineModel(nn.Module):
    """
    MLP with one hidden layer over the flattened image.
    """
    def __init__(self, input_features: int, hidden_units: int, num_classes: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_features, hidden_units),
            nn.ReLU(),
            nn.Linear(hidden_units, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)

class CNN(nn.Module):
    """
    Two convolutional blocks (conv-relu-conv-relu-pool) and a linear classifier.
    """
    def __init__(self, in_channels: int, hidden_units: int, num_classes: int):
        super().__init__()
        self.block_1 = self._make_block(in_channels, hidden_units)
        self.block_2 = self._make_block(hidden_units, hidden_units)
        # Two poolings reduce the image from 28x28 to 7x7
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(hidden_units * 7 * 7, num_classes),
        )

    @staticmethod
    def _make_block(in_channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            conv3x3(in_channels, out_channels),
            nn.ReLU(),
            conv3x3(out_channels, out_channels),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.block_2(self.block_1(x)))

class ResidualBlock(nn.Module):
    """
    Two convolutions with a skip connection: relu(x + conv(relu(conv(x)))).
    """
    def __init__(self, hidden_units: int):
        super().__init__()
        self.conv_1 = conv3x3(hidden_units, hidden_units)
        self.conv_2 = conv3x3(hidden_units, hidden_units)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv_2(self.relu(self.conv_1(x)))
        return self.relu(out + x)

class ResidualCNN(nn.Module):
    """
    Initial convolution, two residual blocks with pooling and a linear classifier.
    """
    def __init__(self, in_channels: int, hidden_units: int, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            conv3x3(in_channels, hidden_units),
            nn.ReLU(),
            ResidualBlock(hidden_units),
            nn.MaxPool2d(kernel_size=2),
            ResidualBlock(hidden_units),
            nn.MaxPool2d(kernel_size=2),
        )
        # Two poolings reduce the image from 28x28 to 7x7
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(hidden_units * 7 * 7, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))