"""
TSM-ResNet50 测试
"""

import pytest
import torch
import numpy as np

from models.temporal import TSMResNet50, tsm_resnet50, ActionRecognitionPostProcess


class TestTSMResNet50:
    """TSM-ResNet50模型测试"""

    def test_model_creation(self):
        """测试模型创建"""
        model = TSMResNet50(
            num_classes=5,
            n_segment=16,
        )
        assert model is not None
        assert model.num_classes == 5

    def test_model_forward(self):
        """测试模型前向传播"""
        model = tsm_resnet50(num_classes=5, n_segment=16)
        model.eval()

        batch_size = 1
        num_frames = 16
        input_tensor = torch.randn(batch_size * num_frames, 3, 224, 224)

        with torch.no_grad():
            output = model(input_tensor)

        assert output is not None
        assert output.shape[-1] == 5

    def test_output_shape(self):
        """测试输出shape"""
        model = tsm_resnet50(num_classes=5, n_segment=16)
        model.eval()

        num_frames = 16
        input_tensor = torch.randn(num_frames, 3, 224, 224)

        with torch.no_grad():
            output = model(input_tensor)

        assert output.shape[-1] == 5


class TestTemporalShift:
    """Temporal Shift模块测试"""

    def test_temporal_shift_creation(self):
        """测试Temporal Shift创建"""
        from models.temporal.tsm_resnet import TemporalShift, BasicBlock

        block = BasicBlock(64, 64)
        tsm = TemporalShift(block, n_segment=8, shift_div=8)
        assert tsm is not None


class TestActionRecognitionPostProcess:
    """动作识别后处理测试"""

    def test_postprocess_creation(self):
        """测试后处理创建"""
        postprocess = ActionRecognitionPostProcess(
            num_classes=5,
        )
        assert postprocess is not None

    def test_postprocess_softmax(self):
        """测试softmax"""
        from models.temporal.postprocess import softmax

        x = np.array([1.0, 2.0, 3.0])
        result = softmax(x)

        assert abs(result.sum() - 1.0) < 1e-6

    def test_postprocess(self):
        """测试后处理"""
        postprocess = ActionRecognitionPostProcess(
            num_classes=5,
        )

        outputs = torch.randn(1, 5)
        results = postprocess(outputs)

        assert len(results) == 1
        class_id, class_name, confidence = results[0]
        assert 0 <= class_id < 5
        assert isinstance(class_name, str)
        assert 0 <= confidence <= 1.0

    def test_decode(self):
        """测试解码"""
        postprocess = ActionRecognitionPostProcess(
            num_classes=5,
        )

        output = np.array([0.1, 0.2, 0.5, 0.1, 0.1])
        result = postprocess.decode(output)

        assert 'class_id' in result
        assert 'class_name' in result
        assert 'confidence' in result
        assert 'probabilities' in result
        assert len(result['probabilities']) == 5
