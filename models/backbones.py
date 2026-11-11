# Copyright 2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

import torch
import torch.nn as nn

__all__ = ["IResNet", "IResNet100"]

# fal published AuraFace as ONNX only, and the weights here were read back out of
# that file. An ONNX export folds every BatchNorm that follows a convolution into
# the convolution, so those BatchNorms no longer exist as separate tensors: the
# convolutions below carry a bias instead, where InsightFace's IResNet has a
# bias-free convolution followed by a BatchNorm. The BatchNorms that come before
# a convolution could not be folded and are still here.


class IBasicBlock(nn.Module):
    """Pre-activation 3x3-3x3 residual block used by IResNet, with bn2 and bn3 folded into the convs."""

    expansion = 1

    def __init__(self, inplanes: int, planes: int, stride: int = 1, downsample: nn.Module | None = None) -> None:
        super().__init__()
        self.bn1 = nn.BatchNorm2d(inplanes, eps=1e-05)
        self.conv1 = nn.Conv2d(inplanes, planes, 3, 1, 1)

        self.prelu = nn.PReLU(planes)

        self.conv2 = nn.Conv2d(planes, planes, 3, stride, 1)

        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.downsample(x) if self.downsample is not None else x

        out = self.bn1(x)
        out = self.conv1(out)
        out = self.prelu(out)
        out = self.conv2(out)

        return out + identity


class IResNet(nn.Module):
    """Improved ResNet (InsightFace flavor). Input must be 112x112, RGB, scaled to [-1, 1].

    Returns the embedding with shape (N, num_features). It is not normalised.
    """

    fc_scale = 7 * 7

    def __init__(self, layers: list[int], num_features: int = 512) -> None:
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, 3, 1, 1)
        self.prelu = nn.PReLU(64)

        self.layer1 = self._make_layer(64, layers[0], stride=2)
        self.layer2 = self._make_layer(128, layers[1], stride=2)
        self.layer3 = self._make_layer(256, layers[2], stride=2)
        self.layer4 = self._make_layer(512, layers[3], stride=2)

        self.bn2 = nn.BatchNorm2d(512, eps=1e-05)

        self.fc = nn.Linear(512 * self.fc_scale, num_features)
        self.features = nn.BatchNorm1d(num_features, eps=1e-05)

    def _make_layer(self, planes: int, blocks: int, stride: int) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != planes:
            # A Sequential of one module, so the tensor keeps its original name, `downsample.0`.
            downsample = nn.Sequential(nn.Conv2d(self.inplanes, planes, 1, stride))
        layers = [IBasicBlock(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(IBasicBlock(planes, planes))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.prelu(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.bn2(x)
        x = torch.flatten(x, 1)

        x = self.fc(x)
        x = self.features(x)

        return x


class IResNet100(IResNet):
    """IResNet-100 backbone of AuraFace (65.2M parameters)."""

    def __init__(self) -> None:
        super().__init__(layers=[3, 13, 30, 3])
