"""
YOLOv8-Pose 模型测试
"""

import pytest
import torch
import numpy as np

from models.body_pose import YOLOv8Pose, yolov8n_pose, YOLOv8PosePostProcess


class TestYOLOv8Pose:
    """YOLOv8-Pose模型测试"""

    def test_model_creation(self):
        """测试模型创建"""
        model = YOLOv8Pose(
            num_classes=80,
            num_keypoints=17,
            depth_multiple=0.33,
            width_multiple=0.25,
        )
        assert model is not None
        assert model.num_classes == 80
        assert model.num_keypoints == 17

    def test_model_forward(self):
        """测试模型前向传播"""
        model = yolov8n_pose()
        model.eval()

        batch_size = 1
        input_tensor = torch.randn(batch_size, 3, 640, 640)

        with torch.no_grad():
            outputs = model(input_tensor)

        assert outputs is not None
        assert isinstance(outputs, list)
        assert len(outputs) == 3

    def test_output_shape(self):
        """测试输出shape"""
        model = yolov8n_pose()
        model.eval()

        input_tensor = torch.randn(1, 3, 640, 640)

        with torch.no_grad():
            outputs = model(input_tensor)

        for output in outputs:
            bs, ch, h, w = output.shape
            assert bs == 1
            assert h == w

    def test_postprocess(self):
        """测试后处理"""
        postprocess = YOLOv8PosePostProcess(
            num_classes=80,
            num_keypoints=17,
            conf_thresh=0.25,
            iou_thresh=0.45,
        )

        dummy_outputs = []
        for stride in [8, 16, 32]:
            h, w = 640 // stride, 640 // stride
            dummy = torch.randn(1, 85 + 17 * 3, h, w)
            dummy_outputs.append(dummy)

        results = postprocess(dummy_outputs, (1080, 1920))

        assert len(results) == 1
        assert 'boxes' in results[0]
        assert 'keypoints' in results[0]


class TestCSPDarknet:
    """CSPDarknet Backbone测试"""

    def test_backbone_creation(self):
        """测试Backbone创建"""
        from models.body_pose.backbone import CSPDarknet

        backbone = CSPDarknet(depth_multiple=0.33, width_multiple=0.25)
        assert backbone is not None

    def test_backbone_forward(self):
        """测试Backbone前向传播"""
        from models.body_pose.backbone import CSPDarknet

        backbone = CSPDarknet(depth_multiple=0.33, width_multiple=0.25)
        backbone.eval()

        input_tensor = torch.randn(1, 3, 640, 640)

        with torch.no_grad():
            features = backbone(input_tensor)

        assert len(features) == 3
        for feat in features:
            assert feat.shape[1] > 0


class TestDecoupledHead:
    """DecoupledHead测试"""

    def test_head_creation(self):
        """测试Head创建"""
        from models.body_pose.head import DecoupledHead

        head = DecoupledHead(
            in_channels=[256, 256, 256],
            num_classes=80,
            num_keypoints=17,
        )
        assert head is not None

    def test_head_forward(self):
        """测试Head前向传播"""
        from models.body_pose.head import DecoupledHead

        head = DecoupledHead(
            in_channels=[256, 256, 256],
            num_classes=80,
            num_keypoints=17,
        )
        head.eval()

        features = [
            torch.randn(1, 256, 80, 80),
            torch.randn(1, 256, 40, 40),
            torch.randn(1, 256, 20, 20),
        ]

        with torch.no_grad():
            outputs = head(features)

        assert len(outputs) == 3
