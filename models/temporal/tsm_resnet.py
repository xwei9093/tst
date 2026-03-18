"""
TSM-ResNet50 时序动作识别模型
Temporal Shift Module + ResNet50
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalShift(nn.Module):
    """
    Temporal Shift Module
    通道时序移位，不增加计算量
    前1/8通道前移，中1/8通道后移，其余不变
    """

    def __init__(self, net, n_segment=8, shift_div=8):
        super().__init__()
        self.net = net
        self.n_segment = n_segment
        self.shift_div = shift_div

    def forward(self, x):
        nt, c, h, w = x.size()
        n_batch = nt // self.n_segment

        x = x.view(n_batch, self.n_segment, c, h, w)

        shift = c // self.shift_div
        out = x.clone()

        out[:, :-1, :shift] = x[:, 1:, :shift]
        out[:, -1, :shift] = x[:, 0, :shift]

        out[:, 1:, c // 2 - shift:c // 2] = x[:, :-1, c // 2 - shift:c // 2]
        out[:, 0, - shift:c // c // 2 2] = x[:, -1, c // 2 - shift:c // 2]

        return out.view(nt, c, h, w)


class TemporalPooling(nn.Module):
    """时序池化"""

    def __init__(self, n_segment=8):
        super().__init__()
        self.n_segment = n_segment

    def forward(self, x):
        nt, c, h, w = x.size()
        n_batch = nt // self.n_segment
        x = x.view(n_batch, self.n_segment, c, h, w)
        x = x.mean(1)
        return x


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv3 = nn.Conv2d(out_channels, out_channels * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class TSMResNet(nn.Module):
    """
    TSM-ResNet50 时序动作识别网络
    输入: 16帧 × 224×224 × 3
    输出: 动作类别
    """

    def __init__(
        self,
        num_classes=400,
        n_segment=8,
        shift_div=8,
        pretrained=None,
    ):
        super().__init__()
        self.in_channels = 64
        self.n_segment = n_segment

        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(Bottleneck, 64, 3, stride=1)
        self.layer2 = self._make_layer(Bottleneck, 128, 4, stride=2)
        self.layer3 = self._make_layer(Bottleneck, 256, 6, stride=2)
        self.layer4 = self._make_layer(Bottleneck, 512, 3, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * Bottleneck.expansion, num_classes)

        self._init_weights()

    def _make_layer(self, block, out_channels, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * block.expansion),
            )

        layers = []
        layers.append(block(self.in_channels, out_channels, stride, downsample))
        self.in_channels = out_channels * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_channels))

        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x

    def temporal_shift(self, n_segment=8, shift_div=8):
        """添加时序移位"""
        for name, module in self.named_modules():
            if 'layer2' in name or 'layer3' in name or 'layer4' in name:
                module = TemporalShift(module, n_segment, shift_div)
        return self


class TSMResNet50(nn.Module):
    """
    完整的TSM-ResNet50模型
    支持时序移位
    """

    def __init__(
        self,
        num_classes=5,
        n_segment=16,
        shift_div=8,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.n_segment = n_segment
        self.shift_div = shift_div

        self.backbone = TSMResNet(
            num_classes=num_classes,
            n_segment=n_segment,
            shift_div=shift_div,
        )

        self.feature_dim = 2048

    def forward(self, x):
        return self.backbone(x)

    def extract_features(self, x):
        """提取特征"""
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)

        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)

        x = self.backbone.avgpool(x)
        x = torch.flatten(x, 1)

        return x


class TSMResNet50Lite(nn.Module):
    """轻量级TSM-ResNet"""

    def __init__(self, num_classes=5, n_segment=16):
        super().__init__()
        self.num_classes = num_classes

        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)

        self.layer1 = self._make_layer(64, 128, 2, stride=2)
        self.layer2 = self._make_layer(128, 256, 2, stride=2)
        self.layer3 = self._make_layer(256, 512, 2, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, in_channels, out_channels, blocks, stride=1):
        downsample = None
        if stride != 1 or in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

        layers = [Bottleneck(in_channels, out_channels, stride, downsample)]
        for _ in range(1, blocks):
            layers.append(Bottleneck(out_channels, out_channels))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x


def tsm_resnet50(num_classes=5, n_segment=16):
    """TSM-ResNet50 工厂函数"""
    return TSMResNet50(num_classes=num_classes, n_segment=n_segment)


def tsm_resnet50_lite(num_classes=5, n_segment=16):
    """轻量级TSM-ResNet50"""
    return TSMResNet50Lite(num_classes=num_classes, n_segment=n_segment)
