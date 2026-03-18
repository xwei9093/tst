"""
匈牙利匹配算法
用于目标跟踪的数据关联
"""

import numpy as np
import scipy
from scipy.spatial.distance import cdist


def linear_assignment(cost_matrix):
    """线性匈牙利匹配"""
    if cost_matrix.size == 0:
        return np.empty((0, 2), dtype=int), tuple(range(cost_matrix.shape[0])), tuple(range(cost_matrix.shape[1]))

    cost_matrix = np.asarray(cost_matrix, dtype=np.float32)
    cost_matrix[cost_matrix > 1e6] = 1e6

    row_ind, col_ind = scipy.optimize.linear_sum_assignment(cost_matrix)
    matches = np.column_stack([row_ind, col_ind])
    unmatched_det = np.array(list(set(range(cost_matrix.shape[0])) - set(row_ind)))
    unmatched_trk = np.array(list(set(range(cost_matrix.shape[1])) - set(col_ind)))

    return matches, unmatched_det, unmatched_trk


def iou_distance(boxes_a, boxes_b):
    """
    计算IoU距离
    boxes_a: (N, 4) - [x1, y1, x2, y2]
    boxes_b: (M, 4)
    """
    if boxes_a.shape[0] == 0 or boxes_b.shape[0] == 0:
        return np.zeros((boxes_a.shape[0], boxes_b.shape[0]))

    area_a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])

    lt = np.maximum(boxes_a[:, None, :2], boxes_b[:, :2])
    rb = np.minimum(boxes_a[:, None, 2:], boxes_b[:, 2:])

    wh = np.clip(rb - lt, 0, None)
    inter = wh[:, :, 0] * wh[:, :, 1]

    union = area_a[:, None] + area_b - inter
    iou = inter / np.maximum(union, 1e-6)

    return 1 - iou


def embedding_distance(embeddings_a, embeddings_b, metric='cosine'):
    """
    计算embedding距离 (ReID特征)
    embeddings_a: (N, D)
    embeddings_b: (M, D)
    """
    if embeddings_a.shape[0] == 0 or embeddings_b.shape[0] == 0:
        return np.zeros((embeddings_a.shape[0], embeddings_b.shape[0]))

    if metric == 'cosine':
        embeddings_a = embeddings_a / np.linalg.norm(embeddings_a, axis=1, keepdims=True)
        embeddings_b = embeddings_b / np.linalg.norm(embeddings_b, axis=1, keepdims=True)
        cost_matrix = 1 - np.dot(embeddings_a, embeddings_b.T)
    else:
        cost_matrix = cdist(embeddings_a, embeddings_b, metric)

    return cost_matrix


def fuse_distance(iou_cost, emb_cost, iou_weight=0.98, emb_weight=0.02):
    """融合IoU距离和embedding距离"""
    return iou_weight * iou_cost + emb_weight * emb_cost


def gate_cost_matrix(tracks, detections, kalman_filter, lambda_=0.98):
    """
    门控成本矩阵
    使用马氏距离过滤不可能的匹配
    """
    num_tracks = len(tracks)
    num_detections = len(detections)

    cost_matrix = np.zeros((num_tracks, num_detections))

    for i, track in enumerate(tracks):
        if track.state is None:
            cost_matrix[i, :] = 1e6
            continue

        measurements = np.array([det.to_xyah()[:4] for det in detections])

        gating_distance = kalman_filter.gating_distance(
            track.mean, track.covariance, measurements, only_position=False
        )
        cost_matrix[i, :] = gating_distance

    cost_matrix[cost_matrix > lambda_] = 1e6

    return cost_matrix
