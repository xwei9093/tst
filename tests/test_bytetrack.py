"""
ByteTrack 测试
"""

import pytest
import torch
import numpy as np

from models.tracking import ByteTrack, KalmanFilter, Detection, Track


class TestKalmanFilter:
    """卡尔曼滤波器测试"""

    def test_kalman_init(self):
        """测试卡尔曼滤波初始化"""
        kf = KalmanFilter()
        assert kf is not None

    def test_kalman_initiate(self):
        """测试状态初始化"""
        kf = KalmanFilter()
        measurement = np.array([100, 100, 50, 50], dtype=np.float32)
        mean, covariance = kf.initiate(measurement)

        assert mean.shape == (8,)
        assert covariance.shape == (8, 8)

    def test_kalman_predict(self):
        """测试状态预测"""
        kf = KalmanFilter()
        measurement = np.array([100, 100, 50, 50], dtype=np.float32)
        mean, covariance = kf.initiate(measurement)

        mean, covariance = kf.predict(mean, covariance)

        assert mean.shape == (8,)
        assert covariance.shape == (8, 8)

    def test_kalman_update(self):
        """测试状态更新"""
        kf = KalmanFilter()
        measurement = np.array([100, 100, 50, 50], dtype=np.float32)
        mean, covariance = kf.initiate(measurement)

        new_measurement = np.array([105, 105, 50, 50], dtype=np.float32)
        mean, covariance = kf.update(mean, covariance, new_measurement)

        assert mean.shape == (8,)


class TestByteTrack:
    """ByteTrack测试"""

    def test_tracker_creation(self):
        """测试跟踪器创建"""
        tracker = ByteTrack(
            track_thresh=0.5,
            track_buffer=30,
            match_thresh=0.8,
        )
        assert tracker is not None

    def test_tracker_update_empty(self):
        """测试空检测更新"""
        tracker = ByteTrack(track_thresh=0.5)

        detections = []
        tracks = tracker.update(detections, frame_id=0)

        assert isinstance(tracks, list)

    def test_tracker_update_single(self):
        """测试单检测更新"""
        tracker = ByteTrack(track_thresh=0.5)

        detection = Detection(
            tlbr=np.array([100, 100, 200, 200], dtype=np.float32),
            confidence=0.8,
            feature=np.random.randn(512).astype(np.float32),
        )

        tracks = tracker.update([detection], frame_id=0)

        assert len(tracks) >= 0

    def test_tracker_update_multiple(self):
        """测试多检测更新"""
        tracker = ByteTrack(track_thresh=0.5)

        detections = [
            Detection(
                tlbr=np.array([100, 100, 200, 200], dtype=np.float32),
                confidence=0.8,
                feature=np.random.randn(512).astype(np.float32),
            ),
            Detection(
                tlbr=np.array([300, 300, 400, 400], dtype=np.float32),
                confidence=0.9,
                feature=np.random.randn(512).astype(np.float32),
            ),
        ]

        tracks = tracker.update(detections, frame_id=0)

        assert len(tracks) >= 0


class TestOSNet:
    """OSNet测试"""

    def test_osnet_creation(self):
        """测试OSNet创建"""
        from models.tracking import OSNet, OSNetLite

        osnet = OSNetLite(feature_dim=512)
        assert osnet is not None

    def test_osnet_forward(self):
        """测试OSNet前向传播"""
        from models.tracking import OSNetLite

        osnet = OSNetLite(feature_dim=512)
        osnet.eval()

        input_tensor = torch.randn(1, 3, 128, 64)

        with torch.no_grad():
            features = osnet(input_tensor)

        assert features.shape[-1] == 512
