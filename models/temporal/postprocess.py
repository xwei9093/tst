"""
TSM-ResNet50 后处理模块
动作分类后处理
"""

import numpy as np
from typing import List, Tuple


ACTION_CLASSES = [
    'take_material',
    'inspect_mark', 
    'insert_bolt',
    'tighten_bolt',
    'idle'
]


def softmax(x):
    """Softmax函数"""
    exp_x = np.exp(x - np.max(x))
    return exp_x / np.sum(exp_x)


class ActionRecognitionPostProcess:
    """动作识别后处理器"""

    def __init__(
        self,
        num_classes=5,
        class_names=None,
    ):
        self.num_classes = num_classes
        self.class_names = class_names or ACTION_CLASSES

    def __call__(self, outputs):
        """
        后处理
        outputs: (B, num_classes)
        返回: List[(class_id, class_name, confidence)]
        """
        results = []
        for output in outputs:
            output = output.cpu().numpy() if hasattr(output, 'cpu') else output
            
            probs = softmax(output)
            class_id = int(np.argmax(probs))
            confidence = float(probs[class_id])
            class_name = self.class_names[class_id]

            results.append((class_id, class_name, confidence))

        return results

    def decode(self, output):
        """解码单个输出"""
        probs = softmax(output)
        class_id = int(np.argmax(probs))
        confidence = float(probs[class_id])
        class_name = self.class_names[class_id]

        return {
            'class_id': class_id,
            'class_name': class_name,
            'confidence': confidence,
            'probabilities': probs.tolist(),
        }
