"""
RTMPose 后处理模块
21关键点解码
"""

import numpy as np
from typing import List, Tuple


HAND_KEYPOINTS = [
    'wrist',
    'thumb_mcp', 'thumb_pip', 'thumb_dip', 'thumb_tip',
    'index_mcp', 'index_pip', 'index_dip', 'index_tip',
    'middle_mcp', 'middle_pip', 'middle_dip', 'middle_tip',
    'ring_mcp', 'ring_pip', 'ring_dip', 'ring_tip',
    'pinky_mcp', 'pinky_pip', 'pinky_dip', 'pinky_tip',
]


def decode_keypoints(simcc_x, simcc_y, input_size=(256, 256)):
    """
    解码SimCC输出为关键点坐标
    simcc_x: (K, bins) x坐标的分类分布
    simcc_y: (K, bins) y坐标的分类分布
    返回: (K, 3) - x, y, confidence
    """
    K = simcc_x.shape[0]
    bins = simcc_x.shape[1]

    x_coords = np.linspace(0, input_size[1], bins)
    y_coords = np.linspace(0, input_size[0], bins)

    x = np.sum(simcc_x * x_coords)
    y = np.sum(simcc_y * y_coords)

    x_conf = np.max(simcc_x, axis=-1)
    y_conf = np.max(simcc_y, axis=-1)
    conf = np.sqrt(x_conf * y_conf)

    keypoints = np.stack([x, y, conf], axis=-1)

    return keypoints


class RTMPosePostProcess:
    """RTMPose后处理器"""

    def __init__(
        self,
        num_keypoints=21,
        input_size=(256, 256),
        score_threshold=0.3,
    ):
        self.num_keypoints = num_keypoints
        self.input_size = input_size
        self.score_threshold = score_threshold

    def __call__(self, outputs):
        """
        后处理
        outputs: (B, K, 3) - 关键点坐标
        返回: List[(K, 3)] - 每张图的keypoints
        """
        results = []
        for output in outputs:
            output = output.cpu().numpy() if hasattr(output, 'cpu') else output

            mask = output[:, 2] > self.score_threshold
            keypoints = output.copy()
            keypoints[~mask, :2] = 0
            keypoints[~mask, 2] = 0

            results.append(keypoints)

        return results

    def decode_batch(self, x_out, y_out):
        """
        解码批量SimCC输出
        x_out: (B, K, bins)
        y_out: (B, K, bins)
        返回: (B, K, 3)
        """
        B = x_out.shape[0]
        K = x_out.shape[1]
        bins = x_out.shape[2]

        x_coords = np.linspace(0, self.input_size[1], bins)
        y_coords = np.linspace(0, self.input_size[0], bins)

        x_out = x_out / x_out.sum(axis=-1, keepdims=True)
        y_out = y_out / y_out.sum(axis=-1, keepdims=True)

        x = np.sum(x_out * x_coords, axis=-1)
        y = np.sum(y_out * y_coords, axis=-1)

        x_conf = np.max(x_out, axis=-1)
        y_conf = np.max(y_out, axis=-1)
        conf = np.sqrt(x_conf * y_conf)

        keypoints = np.stack([x, y, conf], axis=-1)

        return keypoints
