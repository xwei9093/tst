"""
YOLOv8-Pose 完整模型
人体检测 + 17关键点姿态估计
"""

import torch
import torch.nn as nn

from .backbone import CSPDarknet, PANet
from .head import DecoupledHead


class YOLOv8Pose(nn.Module):
    """
    YOLOv8-Pose模型
    输出: 边界框 + 类别概率 + 17关键点
    """

    def __init__(
        self,
        num_classes=80,
        num_keypoints=17,
        depth_multiple=0.33,
        width_multiple=0.25,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_keypoints = num_keypoints

        self.backbone = CSPDarknet(depth_multiple, width_multiple)
        self.panet = PANet(
            in_channels=[256, 512, 1024],
            out_channels=[256, 512, 1024],
            depth_multiple=depth_multiple,
            width_multiple=width_multiple,
        )
        self.head = DecoupledHead(
            in_channels=[256, 256, 256],
            num_classes=num_classes,
            num_keypoints=num_keypoints,
            reg_max=16,
            stride=[8, 16, 32],
        )

    def forward(self, x):
        features = self.backbone(x)
        features = self.panet(features)
        outputs = self.head(features)
        return outputs

    def inference(self, x, conf_thresh=0.25, iou_thresh=0.45):
        """
        推理接口
        返回: List[dict] - 每张图片的检测结果
        """
        outputs = self.forward(x)
        return outputs


def yolov8n_pose():
    """YOLOv8n-Pose 轻量级模型"""
    return YOLOv8Pose(
        num_classes=80,
        num_keypoints=17,
        depth_multiple=0.33,
        width_multiple=0.25,
    )


def yolov8s_pose():
    """YOLOv8s-Pose 小型模型"""
    return YOLOv8Pose(
        num_classes=80,
        num_keypoints=17,
        depth_multiple=0.50,
        width_multiple=0.50,
    )


def yolov8m_pose():
    """YOLOv8m-Pose 中型模型"""
    return YOLOv8Pose(
        num_classes=80,
        num_keypoints=17,
        depth_multiple=0.67,
        width_multiple=0.75,
    )


def yolov8l_pose():
    """YOLOv8l-Pose 大型模型"""
    return YOLOv8Pose(
        num_classes=80,
        num_keypoints=17,
        depth_multiple=1.0,
        width_multiple=1.0,
    )


def yolov8x_pose():
    """YOLOv8x-Pose 超大模型"""
    return YOLOv8Pose(
        num_classes=80,
        num_keypoints=17,
        depth_multiple=1.33,
        width_multiple=1.25,
    )
