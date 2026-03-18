"""
RTMPose 手部关键点估计模型
HRNet backbone + SimCC head
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvModule(nn.Module):
    """卷积模块: Conv + BN + Activ"""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, activation='relu'):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        
        if activation == 'relu':
            self.activation = nn.ReLU(inplace=True)
        elif activation == 'gelu':
            self.activation = nn.GELU()
        else:
            self.activation = nn.Identity()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.activation(x)
        return x


class HRNet(nn.Module):
    """
    High-Resolution Network
    保持高分辨率表示，适合姿态估计任务
    """

    def __init__(self, base_channels=32, num_channels=[32, 64, 128, 256]):
        super().__init__()
        
        self.conv1 = nn.Sequential(
            ConvModule(3, base_channels, 3, 2, 1),
            ConvModule(base_channels, base_channels, 3, 1, 1),
        )

        self.stage1 = nn.Sequential(
            self._make_layer(base_channels, base_channels, 4)
        )

        self.stage2 = nn.Sequential(
            self._make_downsample(base_channels, num_channels[0], 2),
            self._make_layer(num_channels[0], num_channels[0], 4)
        )

        self.stage3 = nn.Sequential(
            self._make_downsample(num_channels[0], num_channels[1], 2),
            self._make_layer(num_channels[1], num_channels[1], 4)
        )

        self.stage4 = nn.Sequential(
            self._make_downsample(num_channels[1], num_channels[2], 2),
            self._make_layer(num_channels[2], num_channels[2], 4)
        )

        self.final_conv = ConvModule(num_channels[2], num_channels[3], 3, 1, 1)

    def _make_layer(self, in_channels, out_channels, num_blocks):
        layers = [ConvModule(in_channels, out_channels, 3, 1, 1)]
        for _ in range(num_blocks - 1):
            layers.append(ConvModule(out_channels, out_channels, 3, 1, 1))
        return nn.Sequential(*layers)

    def _make_downsample(self, in_channels, out_channels, stride=2):
        return ConvModule(in_channels, out_channels, 3, stride, 1)

    def forward(self, x):
        x = self.conv1(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.final_conv(x)
        return x


class SimCC(nn.Module):
    """
    Simultaneous Classification
    将连续坐标转换为分类问题
    """

    def __init__(self, in_channels, num_keypoints, sigma=6.0):
        super().__init__()
        self.num_keypoints = num_keypoints
        self.sigma = sigma

        self.cls_x = nn.Sequential(
            ConvModule(in_channels, in_channels // 2, 3, 1, 1),
            ConvModule(in_channels // 2, in_channels // 2, 3, 1, 1),
            nn.Conv2d(in_channels // 2, num_keypoints * 2, 1),
        )

        self.cls_y = nn.Sequential(
            ConvModule(in_channels, in_channels // 2, 3, 1, 1),
            ConvModule(in_channels // 2, in_channels // 2, 3, 1, 1),
            nn.Conv2d(in_channels // 2, num_keypoints * 2, 1),
        )

    def forward(self, x):
        x_out = x
        x = self.cls_x(x)
        y = self.cls_y(x_out)

        x = x.reshape(x.size(0), self.num_keypoints, 2, -1)
        y = y.reshape(y.size(0), self.num_keypoints, 2, -1)

        return x, y


class RTMPose(nn.Module):
    """
    RTMPose 手部关键点估计
    输入: 256x256 手部ROI
    输出: 21关键点 (x, y, confidence)
    """

    def __init__(
        self,
        num_keypoints=21,
        input_size=(256, 256),
        in_channels=256,
        simcc_bins=45,
    ):
        super().__init__()
        self.num_keypoints = num_keypoints
        self.input_size = input_size
        self.simcc_bins = simcc_bins

        self.backbone = HRNet(base_channels=32, num_channels=[32, 64, 128, 256])

        self.head = SimCC(
            in_channels=in_channels,
            num_keypoints=num_keypoints,
            sigma=simcc_bins / 12.0,
        )

    def forward(self, x):
        features = self.backbone(x)
        x_out, y_out = self.head(features)
        return x_out, y_out

    def inference(self, x):
        """
        推理接口
        返回: (N, 21, 3) - x, y, confidence
        """
        x_out, y_out = self.forward(x)
        return self._decode(x_out, y_out)

    def _decode(self, x_out, y_out):
        """
        解码SimCC输出
        x_out: (B, K, 2, bins)
        y_out: (B, K, 2, bins)
        """
        B, K, _, bins = x_out.shape

        x_out = F.softmax(x_out, dim=-1)
        y_out = F.softmax(y_out, dim=-1)

        x_coords = torch.arange(bins, device=x_out.device, dtype=torch.float32)
        y_coords = torch.arange(bins, device=y_out.device, dtype=torch.float32)

        x_coords = x_coords / (bins - 1) * self.input_size[1]
        y_coords = y_coords / (bins - 1) * self.input_size[0]

        x = (x_out * x_coords).sum(dim=-1)
        y = (y_out * y_coords).sum(dim=-1)

        x_conf = x_out.max(dim=-1)[0]
        y_conf = y_out.max(dim=-1)[0]
        conf = (x_conf * y_conf).sqrt()

        keypoints = torch.stack([x, y, conf], dim=-1)

        return keypoints


class RTMPoseLite(nn.Module):
    """轻量级RTMPose"""

    def __init__(self, num_keypoints=21):
        super().__init__()
        self.num_keypoints = num_keypoints

        self.backbone = nn.Sequential(
            ConvModule(3, 32, 3, 2, 1),
            ConvModule(32, 32, 3, 1, 1),
            ConvModule(32, 64, 3, 2, 1),
            ConvModule(64, 64, 3, 1, 1),
            ConvModule(64, 128, 3, 2, 1),
            ConvModule(128, 128, 3, 1, 1),
            ConvModule(128, 256, 3, 2, 1),
            ConvModule(256, 256, 3, 1, 1),
        )

        self.head = SimCC(in_channels=256, num_keypoints=num_keypoints, sigma=6.0)

    def forward(self, x):
        features = self.backbone(x)
        x_out, y_out = self.head(features)
        return x_out, y_out


def rtmpose_hand():
    """RTMPose 手部模型"""
    return RTMPose(
        num_keypoints=21,
        input_size=(256, 256),
        in_channels=256,
        simcc_bins=45,
    )


def rtmpose_hand_lite():
    """轻量级RTMPose手部模型"""
    return RTMPoseLite(num_keypoints=21)
