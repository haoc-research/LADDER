"""Baseline networks and their training settings (as used for the paper)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def build_xception():
    """timm Xception with ImageNet weights, last layer replaced by one output."""
    import timm
    model = timm.create_model("xception", pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


class InceptionLayer(nn.Module):
    def __init__(self, in_ch, a, b, c, d):
        super().__init__()
        self.branch1 = nn.Sequential(nn.Conv2d(in_ch, a, 1), nn.ReLU(inplace=True))
        self.branch2 = nn.Sequential(nn.Conv2d(in_ch, b, 1), nn.ReLU(inplace=True),
                                     nn.Conv2d(b, b, 3, dilation=1, padding=1), nn.ReLU(inplace=True))
        self.branch3 = nn.Sequential(nn.Conv2d(in_ch, c, 1), nn.ReLU(inplace=True),
                                     nn.Conv2d(c, c, 3, dilation=2, padding=2), nn.ReLU(inplace=True))
        self.branch4 = nn.Sequential(nn.Conv2d(in_ch, d, 1), nn.ReLU(inplace=True),
                                     nn.Conv2d(d, d, 3, dilation=3, padding=3), nn.ReLU(inplace=True))

    def forward(self, x):
        return torch.cat([self.branch1(x), self.branch2(x), self.branch3(x), self.branch4(x)], 1)


class MesoInception4(nn.Module):
    """MesoInception4 (Afchar et al., 2018) for 256 x 256 inputs."""

    def __init__(self):
        super().__init__()
        self.inception1 = InceptionLayer(3, 1, 4, 4, 2)
        self.bn1, self.pool1 = nn.BatchNorm2d(11), nn.MaxPool2d(2, stride=2)
        self.inception2 = InceptionLayer(11, 2, 4, 4, 2)
        self.bn2, self.pool2 = nn.BatchNorm2d(12), nn.MaxPool2d(2, stride=2)
        self.conv3, self.bn3, self.pool3 = nn.Conv2d(12, 16, 5, padding=2), nn.BatchNorm2d(16), nn.MaxPool2d(2, 2)
        self.conv4, self.bn4, self.pool4 = nn.Conv2d(16, 16, 5, padding=2), nn.BatchNorm2d(16), nn.MaxPool2d(4, 4)
        self.flatten, self.drop1 = nn.Flatten(), nn.Dropout(0.5)
        self.fc1, self.leaky = nn.Linear(16 * 8 * 8, 16), nn.LeakyReLU(0.1, inplace=True)
        self.drop2, self.fc2 = nn.Dropout(0.5), nn.Linear(16, 1)

    def forward(self, x):
        x = self.pool1(torch.relu(self.bn1(self.inception1(x))))
        x = self.pool2(torch.relu(self.bn2(self.inception2(x))))
        x = self.pool3(torch.relu(self.bn3(self.conv3(x))))
        x = self.pool4(torch.relu(self.bn4(self.conv4(x))))
        x = self.leaky(self.fc1(self.drop1(self.flatten(x))))
        return self.fc2(self.drop2(x)).squeeze(-1)


# input size, ImageNet normalization, epochs, lr, batch, patience, eta_min of the cosine schedule
ARCH = {
    "xception": dict(build=build_xception, size=299, imagenet=True, epochs=5, lr=1e-4,
                     batch=32, patience=5, eta_min=1e-6),
    "meso": dict(build=MesoInception4, size=256, imagenet=False, epochs=60, lr=3e-4,
                 batch=128, patience=30, eta_min=1e-5),
}


def to_tensor(imgs_uint8: np.ndarray, imagenet: bool) -> torch.Tensor:
    """(N, H, W, 3) uint8 RGB -> (N, 3, H, W) float: /255, then ImageNet mean/std for Xception.
    The same normalization is used for training and testing."""
    x = torch.from_numpy(np.ascontiguousarray(imgs_uint8)).permute(0, 3, 1, 2).float().div_(255.0)
    if imagenet:
        x = (x - torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)) / torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return x
