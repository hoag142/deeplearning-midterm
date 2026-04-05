# -*- coding: utf-8 -*-
"""
Model M1 - Custom CNN for 5-class animal classification
Based on NetBT2 architecture with modifications:
- Added BatchNorm after each conv block
- Adjusted channel sizes: 64->32->64->128->256->128->256
- n_class=5 for: dog, cat, bird, elephant, rabbit
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T


class moduleDPBN(nn.Module):
    """Depthwise-separable convolution block with BatchNorm."""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=0):
        super(moduleDPBN, self).__init__()
        self.dw = nn.Conv2d(in_channels, in_channels, kernel_size=kernel_size,
                            stride=stride, padding=padding, groups=in_channels, bias=False)
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.pw = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = F.relu(self.bn1(self.dw(x)))
        x = F.relu(self.bn2(self.pw(x)))
        return x


class ModelM1(nn.Module):
    """
    M1 model for 5-class animal classification.
    Input: RGB image (3 channels), any size >= 32x32
    Preprocessing: Gaussian blur multi-scale (9 channels total)
    n_class: number of output classes (default 5)
    """
    def __init__(self, n_class=5):
        super(ModelM1, self).__init__()
        # 9-channel input (3 RGB + 6 Gaussian-blurred grayscale at different sigmas)
        self.conv1 = moduleDPBN(in_channels=9,   out_channels=64,  kernel_size=5, stride=1, padding=2)
        self.conv2 = moduleDPBN(in_channels=64,  out_channels=32,  kernel_size=3, stride=2, padding=1)
        self.conv3 = moduleDPBN(in_channels=32,  out_channels=64,  kernel_size=5, stride=1, padding=2)
        self.maxpool = nn.MaxPool2d(2, 2)
        self.conv4 = moduleDPBN(in_channels=64,  out_channels=128, kernel_size=3, stride=1, padding=1)
        self.conv5 = moduleDPBN(in_channels=128, out_channels=256, kernel_size=3, stride=2, padding=1)
        self.conv6 = moduleDPBN(in_channels=256, out_channels=128, kernel_size=1, stride=1, padding=0)
        self.conv7 = moduleDPBN(in_channels=128, out_channels=256, kernel_size=3, stride=2, padding=1)
        self.dropout = nn.Dropout(p=0.4)
        self.avgpool = nn.AdaptiveAvgPool2d(output_size=1)
        self.fc = nn.Linear(256, n_class)

    def forward(self, x):
        # Gaussian blur preprocessing (same as teacher's design)
        x_gray = T.functional.rgb_to_grayscale(x)
        x_Gau1 = T.GaussianBlur(kernel_size=3, sigma=(0.5, 0.5))(x_gray)
        x_Gau2 = T.GaussianBlur(kernel_size=3, sigma=(0.7, 0.7))(x_gray)
        x_Gau3 = T.GaussianBlur(kernel_size=3, sigma=(0.9, 0.9))(x_gray)
        x_Gau4 = T.GaussianBlur(kernel_size=3, sigma=(1.1, 1.1))(x_gray)
        x_Gau5 = T.GaussianBlur(kernel_size=3, sigma=(1.3, 1.3))(x_gray)
        x_Gau6 = T.GaussianBlur(kernel_size=3, sigma=(1.5, 1.5))(x_gray)
        x = torch.cat((x, x_Gau1, x_Gau2, x_Gau3, x_Gau4, x_Gau5, x_Gau6), dim=1)

        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.maxpool(x)
        x = self.conv4(x)
        x = self.conv5(x)
        x = self.conv6(x)
        x = self.conv7(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)
        return x
