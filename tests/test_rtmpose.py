"""
RTMPose 测试
"""

import pytest
import torch
import numpy as np

from models.hand_pose import RTMPose, rtmpose_hand, RTMPosePostProcess


class TestRTMPose:
    """RTMPose模型测试"""

    def test_model_creation(self):
        """测试模型创建"""
        model = RTMPose(
            num_keypoints=21,
            input_size=(256, 256),
            in_channels=256,
        )
        assert model is not None
        assert model.num_keypoints == 21

    def test_model_forward(self):
        """测试模型前向传播"""
        model = rtmpose_hand()
        model.eval()

        batch_size = 1
        input_tensor = torch.randn(batch_size, 3, 256, 256)

        with torch.no_grad():
            x_out, y_out = model(input_tensor)

        assert x_out is not None
        assert y_out is not None

    def test_output_shape(self):
        """测试输出shape"""
        model = rtmpose_hand()
        model.eval()

        input_tensor = torch.randn(1, 3, 256, 256)

        with torch.no_grad():
            x_out, y_out = model(input_tensor)

        B, K, _, bins = x_out.shape
        assert K == 21

    def test_inference(self):
        """测试推理"""
        model = rtmpose_hand()
        model.eval()

        input_tensor = torch.randn(1, 3, 256, 256)

        with torch.no_grad():
            keypoints = model.inference(input_tensor)

        assert keypoints.shape == (1, 21, 3)


class TestHRNet:
    """HRNet Backbone测试"""

    def test_hrnet_creation(self):
        """测试HRNet创建"""
        from models.hand_pose.rtmpose import HRNet

        hrnet = HRNet(base_channels=32)
        assert hrnet is not None

    def test_hrnet_forward(self):
        """测试HRNet前向传播"""
        from models.hand_pose.rtmpose import HRNet

        hrnet = HRNet(base_channels=32)
        hrnet.eval()

        input_tensor = torch.randn(1, 3, 256, 256)

        with torch.no_grad():
            features = hrnet(input_tensor)

        assert features.shape[1] > 0


class TestSimCC:
    """SimCC Head测试"""

    def test_simcc_creation(self):
        """测试SimCC创建"""
        from models.hand_pose.rtmpose import SimCC

        simcc = SimCC(in_channels=256, num_keypoints=21)
        assert simcc is not None

    def test_simcc_forward(self):
        """测试SimCC前向传播"""
        from models.hand_pose.rtmpose import SimCC

        simcc = SimCC(in_channels=256, num_keypoints=21)
        simcc.eval()

        features = torch.randn(1, 256, 16, 16)

        with torch.no_grad():
            x_out, y_out = simcc(features)

        B, K, _, bins = x_out.shape
        assert K == 21


class TestRTMPosePostProcess:
    """RTMPose后处理测试"""

    def test_postprocess_creation(self):
        """测试后处理创建"""
        postprocess = RTMPosePostProcess(
            num_keypoints=21,
            input_size=(256, 256),
        )
        assert postprocess is not None

    def test_postprocess(self):
        """测试后处理"""
        postprocess = RTMPosePostProcess(
            num_keypoints=21,
            input_size=(256, 256),
        )

        outputs = torch.randn(1, 21, 3)
        results = postprocess(outputs)

        assert len(results) == 1
        assert results[0].shape == (21, 3)
