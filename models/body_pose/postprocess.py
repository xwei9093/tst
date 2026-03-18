"""
YOLOv8-Pose 后处理模块
NMS + 关键点坐标解码
"""

import torch
import numpy as np
from typing import List, Tuple, Dict


COCO_KEYPOINTS = [
    'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
    'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
    'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
    'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
]


def box_iou(box1, box2):
    """计算IoU"""
    def box_area(box):
        return (box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1])

    area1 = box_area(box1)
    area2 = box_area(box2)

    lt = torch.maximum(box1[:, None, :2], box2[:, :2])
    rb = torch.minimum(box1[:, None, 2:], box2[:, 2:])

    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]

    union = area1[:, None] + area2 - inter
    iou = inter / union.clamp(min=1e-6)
    return iou


def nms(boxes, scores, iou_threshold=0.45):
    """Non-Maximum Suppression"""
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.int64, device=boxes.device)

    boxes = boxes.float()
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    areas = (x2 - x1) * (y2 - y1)
    _, order = scores.sort(0, descending=True)

    keep = []
    while order.numel() > 0:
        if order.numel() == 1:
            keep.append(order.item())
            break

        i = order[0]
        keep.append(i.item())

        xx1 = torch.maximum(x1[i], x1[order[1:]])
        yy1 = torch.maximum(y1[i], y1[order[1:]])
        xx2 = torch.minimum(x2[i], x2[order[1:]])
        yy2 = torch.minimum(y2[i], y2[order[1:]])

        w = (xx2 - xx1).clamp(min=0)
        h = (yy2 - yy1).clamp(min=0)
        inter = w * h

        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)

        mask = iou <= iou_threshold
        order = order[1:][mask]

    return torch.tensor(keep, dtype=torch.int64, device=boxes.device)


def decode_keypoints(kpt_output, img_height, img_width):
    """
    解码关键点坐标
    kpt_output: (num_keypoints * 3,) = [x1, y1, v1, x2, y2, v2, ...]
    返回: (num_keypoints, 3) - x, y, visibility
    """
    num_keypoints = len(COCO_KEYPOINTS)
    keypoints = np.zeros((num_keypoints, 3), dtype=np.float32)

    for i in range(num_keypoints):
        x = kpt_output[i * 3]
        y = kpt_output[i * 3 + 1]
        v = kpt_output[i * 3 + 2]

        keypoints[i, 0] = x * img_width
        keypoints[i, 1] = y * img_height
        keypoints[i, 2] = v

    return keypoints


class YOLOv8PosePostProcess:
    """YOLOv8-Pose后处理器"""

    def __init__(
        self,
        num_classes=80,
        num_keypoints=17,
        conf_thresh=0.25,
        iou_thresh=0.45,
        max_det=300,
    ):
        self.num_classes = num_classes
        self.num_keypoints = num_keypoints
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.max_det = max_det

    def __call__(self, outputs, img_shape):
        """
        后处理
        outputs: List[Tensor] - 三个尺度的输出
        img_shape: (height, width)
        """
        img_h, img_w = img_shape

        outputs = self._postprocess_single_output(outputs, img_h, img_w)
        return outputs

    def _postprocess_single_output(self, outputs, img_h, img_w):
        """处理单张图片的输出"""
        pred_batch = []

        for level_idx, pred in enumerate(outputs):
            bs, _, h, w = pred.shape
            stride = 8 * (2 ** level_idx)

            yv, xv = torch.meshgrid(
                [torch.arange(h, device=pred.device), torch.arange(w, device=pred.device)],
                indexing='ij'
            )
            grid = torch.stack([xv, yv], 2).float() * stride

            pred = pred.view(bs, self.num_classes + 4 + self.num_keypoints * 3, -1)
            pred = pred.permute(0, 2, 1).contiguous()

            box_xywh = pred[:, :, 4:8].sigmoid() * stride + grid
            conf = pred[:, :, 4:5].sigmoid()
            cls_conf = pred[:, :, 8:8 + self.num_classes].sigmoid()

            kpt = pred[:, :, 8 + self.num_classes:].reshape(-1, self.num_keypoints, 3)
            kpt[..., 0] = kpt[..., 0] * stride + grid[:, :, 0:1]
            kpt[..., 1] = kpt[..., 1] * stride + grid[:, :, 1:2]

            pred_batch.append(torch.cat([box_xywh, conf, cls_conf, kpt], dim=-1))

        predictions = torch.cat(pred_batch, dim=1)

        results = []
        for pred in predictions:
            conf_mask = pred[:, 4] > self.conf_thresh
            pred = pred[conf_mask]

            if pred.shape[0] == 0:
                results.append({
                    'boxes': np.zeros((0, 4), dtype=np.float32),
                    'scores': np.zeros((0,), dtype=np.float32),
                    'class_ids': np.zeros((0,), dtype=np.int64),
                    'keypoints': np.zeros((0, 17, 3), dtype=np.float32),
                })
                continue

            scores = pred[:, 4] * pred[:, 5:5 + self.num_classes].max(dim=1)[0]
            class_ids = pred[:, 5:5 + self.num_classes].argmax(dim=1)

            boxes = pred[:, :4]
            keypoints = pred[:, 8 + self.num_classes:].reshape(-1, self.num_keypoints, 3)

            boxes[:, 0] -= boxes[:, 2] / 2
            boxes[:, 1] -= boxes[:, 3] / 2

            keep_idx = nms(boxes, scores, self.iou_thresh)
            keep_idx = keep_idx[:self.max_det]

            boxes = boxes[keep_idx].cpu().numpy()
            scores = scores[keep_idx].cpu().numpy()
            class_ids = class_ids[keep_idx].cpu().numpy()
            keypoints = keypoints[keep_idx].cpu().numpy()

            keypoints[:, :, 0] = keypoints[:, :, 0] / img_w
            keypoints[:, :, 1] = keypoints[:, :, 1] / img_h
            keypoints[:, :, 2] = keypoints[:, :, 2].clip(0, 2)

            results.append({
                'boxes': boxes.astype(np.float32),
                'scores': scores.astype(np.float32),
                'class_ids': class_ids.astype(np.int64),
                'keypoints': keypoints.astype(np.float32),
            })

        return results
