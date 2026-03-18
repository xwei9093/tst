"""
YOLOv8-Pose Backbone模块
CSPDarknet53 + C2f + SPPF
"""

import torch
import torch.nn as nn


class Conv(nn.Module):
    """标准卷积: Conv2d + BatchNorm + SiLU"""

    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, padding=None, groups=1):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    """CSP Bottleneck"""

    def __init__(self, in_channels, out_channels, shortcut=True, groups=1, k=(3, 3), e=0.5):
        super().__init__()
        hidden_channels = int(out_channels * e)
        self.conv1 = Conv(in_channels, hidden_channels, 1, 1)
        self.conv2 = Conv(hidden_channels, out_channels, k[0], 1, groups=groups)
        self.add = shortcut and in_channels == out_channels

    def forward(self, x):
        return x + self.conv2(self.conv1(x)) if self.add else self.conv2(self.conv1(x))


class C2f(nn.Module):
    """
    CSP Bottleneck with 2 Convolutions
    梯度流更丰富，替代C3模块
    """

    def __init__(self, in_channels, out_channels, n=1, shortcut=False, groups=1, e=0.5):
        super().__init__()
        self.hidden_channels = int(out_channels * e)
        self.cv1 = Conv(in_channels, 2 * self.hidden_channels, 1, 1)
        self.cv2 = Conv((2 + n) * self.hidden_channels, out_channels, 1)
        self.m = nn.ModuleList(
            Bottleneck(self.hidden_channels, self.hidden_channels, shortcut, groups, k=((3, 3), (3, 3)), e=1.0)
            for _ in range(n)
        )

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast"""

    def __init__(self, in_channels, out_channels, k=5):
        super().__init__()
        hidden_channels = in_channels // 2
        self.conv1 = Conv(in_channels, hidden_channels, 1, 1)
        self.conv2 = Conv(hidden_channels * 4, out_channels, 1, 1)
        self.maxpool = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x):
        x = self.conv1(x)
        y1 = self.maxpool(x)
        y2 = self.maxpool(y1)
        y3 = self.maxpool(y2)
        return self.conv2(torch.cat([x, y1, y2, y3], 1))


class CSPDarknet(nn.Module):
    """CSPDarknet53 Backbone"""

    def __init__(self, depth_multiple=0.33, width_multiple=0.25):
        super().__init__()
        self.depth_multiple = depth_multiple
        self.width_multiple = width_multiple

        def make_divisible(x, divisor=8):
            return int((x + divisor / 2) // divisor * divisor)

        channels = [64, 128, 256, 512, 1024]
        depths = [3, 6, 9, 3]

        ch = [make_divisible(c * width_multiple) for c in channels]
        dep = [max(round(d * depth_multiple), 1) for d in depths]

        self.stem = Conv(3, ch[0], 6, 2, 2)

        self.stage1 = nn.Sequential(
            Conv(ch[0], ch[1], 3, 2),
            C2f(ch[1], ch[1], n=dep[0], shortcut=True),
        )

        self.stage2 = nn.Sequential(
            Conv(ch[1], ch[2], 3, 2),
            C2f(ch[2], ch[2], n=dep[1], shortcut=True),
        )

        self.stage3 = nn.Sequential(
            Conv(ch[2], ch[3], 3, 2),
            C2f(ch[3], ch[3], n=dep[2], shortcut=True),
        )

        self.stage4 = nn.Sequential(
            Conv(ch[3], ch[4], 3, 2),
            C2f(ch[4], ch[4], n=dep[3], shortcut=True),
            SPPF(ch[4], ch[4], 5),
        )

    def forward(self, x):
        x = self.stem(x)
        x1 = self.stage1(x)
        x2 = self.stage2(x1)
        x3 = self.stage3(x2)
        x4 = self.stage4(x3)
        return x2, x3, x4


class PANet(nn.Module):
    """Path Aggregation Network"""

    def __init__(self, in_channels, out_channels, depth_multiple=0.33, width_multiple=0.25):
        super().__init__()

        def make_divisible(x, divisor=8):
            return int((x + divisor / 2) // divisor * divisor)

        ch = [make_divisible(c * width_multiple) for c in in_channels]
        dep = [max(round(d * depth_multiple), 1) for d in [3, 6, 9, 3]]

        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')

        self.lateral_conv0 = Conv(ch[2], ch[3], 1)
        self.c3_p4 = C2f(ch[3] + ch[1], ch[2], n=dep[2])

        self.reduce_conv1 = Conv(ch[2], ch[2], 1)
        self.c3_p3 = C2f(ch[2] + ch[0], ch[1], n=dep[1])

        self.bu_conv2 = Conv(ch[1], ch[1], 3, 2)
        self.c3_n3 = C2f(ch[1] + ch[2], ch[2], n=dep[2])

        self.bu_conv1 = Conv(ch[2], ch[2], 3, 2)
        self.c3_n4 = C2f(ch[2] + ch[3], ch[3], n=dep[3])

    def forward(self, features):
        x2, x3, x4 = features

        p4 = self.lateral_conv0(x4)
        p4 = self.upsample(p4)
        p4 = torch.cat([p4, x3], 1)
        p4 = self.c3_p4(p4)

        p3 = self.reduce_conv1(p4)
        p3 = self.upsample(p3)
        p3 = torch.cat([p3, x2], 1)
        p3 = self.c3_p3(p3)

        n3 = self.bu_conv2(p3)
        n3 = torch.cat([n3, p4], 1)
        n3 = self.c3_n3(n3)

        n4 = self.bu_conv1(n3)
        n4 = torch.cat([n4, x4], 1)
        n4 = self.c3_n4(n4)

        return p3, n3, n4
