"""
YOLOv8-Pose模型模块
"""

from .yolov8_pose import YOLOv8Pose, yolov8n_pose, yolov8s_pose, yolov8m_pose
from .postprocess import YOLOv8PosePostProcess, COCO_KEYPOINTS

__all__ = [
    'YOLOv8Pose',
    'yolov8n_pose',
    'yolov8s_pose', 
    'yolov8m_pose',
    'YOLOv8PosePostProcess',
    'COCO_KEYPOINTS',
]
