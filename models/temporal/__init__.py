"""
时序动作识别模块
"""

from .tsm_resnet import TSMResNet, TSMResNet50, tsm_resnet50, tsm_resnet50_lite
from .postprocess import ActionRecognitionPostProcess, ACTION_CLASSES

__all__ = [
    'TSMResNet',
    'TSMResNet50',
    'tsm_resnet50',
    'tsm_resnet50_lite',
    'ActionRecognitionPostProcess',
    'ACTION_CLASSES',
]
