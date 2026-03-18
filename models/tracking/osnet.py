"""
OSNet (Omni-Scale Network) 行人重识别模型
用于长遮挡后的身份恢复
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvLayer(nn.Module):
    """可分离卷积层"""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class ChannelAttention(nn.Module):
    """通道注意力"""

    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = self.sigmoid(avg_out + max_out)
        return x * out


class OSNet(nn.Module):
    """
    Omni-Scale Network
    轻量级ReID网络，输出512维特征向量
    """

    def __init__(self, num_classes=1000, feature_dim=512, blocks=[3, 4, 6, 3], channels=[64, 128, 256, 512]):
        super().__init__()
        self.feature_dim = feature_dim
        self.num_classes = num_classes

        self.conv1 = ConvLayer(3, channels[0], 3, 1, 1)

        self.conv2 = self._make_layer(channels[0], channels[1], blocks[0], stride=2)
        self.conv3 = self._make_layer(channels[1], channels[2], blocks[1], stride=2)
        self.conv4 = self._make_layer(channels[2], channels[3], blocks[2], stride=2)

        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(channels[3], feature_dim)
        self.bn = nn.BatchNorm1d(feature_dim)

        if num_classes > 0:
            self.classifier = nn.Linear(feature_dim, num_classes)

        self._init_weights()

    def _make_layer(self, in_channels, out_channels, blocks, stride=1):
        layers = []

        layers.append(OSBlock(in_channels, out_channels, stride=stride))

        for _ in range(1, blocks):
            layers.append(OSBlock(out_channels, out_channels))

        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)

        x = self.global_avgpool(x)
        x = x.view(x.size(0), -1)

        x = self.fc(x)
        x = self.bn(x)
        x = F.normalize(x, p=2, dim=1)

        if self.training and self.num_classes > 0:
            x = self.classifier(x)

        return x

    def get_embedding(self, x):
        """获取特征向量"""
        with torch.no_grad():
            x = self.forward(x)
            x = x[:, :self.feature_dim]
        return x


class OSBlock(nn.Module):
    """Omni-Scale Block"""

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        mid_channels = out_channels // 4
        if mid_channels < 1:
            mid_channels = 1

        self.conv1 = ConvLayer(in_channels, mid_channels, 1, 1, 0)
        self.conv2a = ConvLayer(mid_channels, mid_channels, 3, stride, 1, groups=mid_channels)
        self.conv2b = ConvLayer(mid_channels, mid_channels, 3, 1, 1, groups=mid_channels)
        self.conv2c = ConvLayer(mid_channels, mid_channels, 3, 1, 1, groups=mid_channels)

        self.channel_attention = ChannelAttention(out_channels)

        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.conv2a(out)
        out = self.conv2b(out)
        out = self.conv2c(out)

        out = self.channel_attention(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out = out + identity
        return out


class OSNetLite(nn.Module):
    """轻量级OSNet"""

    def __init__(self, feature_dim=512, num_classes=0):
        super().__init__()
        self.feature_dim = feature_dim

        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, 1, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            OSBlock(64, 64),
            OSBlock(64, 64),
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            OSBlock(128, 128),
            OSBlock(128, 128),
        )

        self.conv4 = nn.Sequential(
            nn.Conv2d(128, 256, 3, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            OSBlock(256, 256),
            OSBlock(256, 256),
        )

        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(256, feature_dim)
        self.bn = nn.BatchNorm1d(feature_dim)

        if num_classes > 0:
            self.classifier = nn.Linear(feature_dim, num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)

        x = self.global_avgpool(x)
        x = x.view(x.size(0), -1)

        x = self.fc(x)
        x = self.bn(x)
        x = F.normalize(x, p=2, dim=1)

        return x


def osnet_x0_25():
    """OSNet x0.25 (最轻量)"""
    return OSNetLite(feature_dim=512)


def osnet_x0_5():
    """OSNet x0.5"""
    model = OSNetLite(feature_dim=512)
    return model


def osnet_ain():
    """OSNet-AIN"""
    return OSNet(feature_dim=512, blocks=[2, 2, 2, 2], channels=[32, 64, 128, 256])
