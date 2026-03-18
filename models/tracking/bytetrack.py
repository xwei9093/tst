"""
ByteTrack 多目标跟踪器
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
import torch

from .kalman_filter import KalmanFilter
from .matching import linear_assignment, iou_distance, embedding_distance, gate_cost_matrix


@dataclass
class TrackState:
    """跟踪状态枚举"""
    New = 'new'
    Tracked = 'tracked'
    Lost = 'lost'
    Removed = 'removed'


@dataclass
class Track:
    """单目标跟踪"""
    track_id: int
    mean: np.ndarray
    covariance: np.ndarray
    state: str = TrackState.New
    is_activated: bool = False
    tracklet_len: int = 0
    age: int = 0
    features: List[np.ndarray] = field(default_factory=list)
    curr_feature: Optional[np.ndarray] = None
    last_appearance: int = 0

    def to_xyah(self):
        """转换为 [center_x, center_y, aspect_ratio, height]"""
        ret = self.mean[:4].copy()
        ret[2] *= ret[3]
        return ret

    def to_tlbr(self):
        """转换为 [x1, y1, x2, y2]"""
        ret = self.to_xyah()
        ret[:2] -= ret[2:] / 2
        ret[2:] += ret[:2]
        return ret


@dataclass
class Detection:
    """检测结果"""
    tlbr: np.ndarray
    confidence: float
    feature: Optional[np.ndarray] = None

    def to_xyah(self):
        ret = self.tlbr.copy()
        ret[2:] -= ret[:2]
        ret[:2] += ret[2:] / 2
        return ret


class ByteTrack:
    """
    ByteTrack多目标跟踪器
    特点: 高分框+低分框两阶段关联
    """

    def __init__(
        self,
        track_thresh=0.5,
        track_buffer=30,
        match_thresh=0.8,
        lost_count_threshold=30,
        iou_threshold=0.3,
        min_box_area=10,
        aspect_ratio_thresh=1.6,
    ):
        self.track_thresh = track_thresh
        self.track_buffer = track_buffer
        self.match_thresh = match_thresh
        self.lost_count_threshold = lost_count_threshold
        self.iou_threshold = iou_threshold
        self.min_box_area = min_box_area
        self.aspect_ratio_thresh = aspect_ratio_thresh

        self.kalman_filter = KalmanFilter()

        self.tracked_tracks: List[Track] = []
        self.lost_tracks: List[Track] = []
        self.removed_tracks: List[Track] = []

        self.frame_id = 0
        self.max_track_id = 0

    def update(self, detections: List[Detection], frame_id: int) -> List[Track]:
        """
        更新跟踪器
        detections: 当前帧的检测结果
        frame_id: 帧ID
        返回: 活跃跟踪列表
        """
        self.frame_id = frame_id

        activated_tracks = []
        refind_tracks = []
        lost_tracks = []
        removed_tracks = []

        if len(detections) > 0:
            detections_high = [det for det in detections if det.confidence >= self.track_thresh]
            detections_low = [det for det in detections if det.confidence < self.track_thresh]

            detections_high = self._filter_detections(detections_high)

            undetected_tracks = [track for track in self.tracked_tracks if not track.is_activated]

            detections_high = detections_high + detections_low
        else:
            detections_high = []
            detections_low = []
            undetected_tracks = []

        tracked_tracks_save = self.tracked_tracks.copy()
        self.tracked_tracks = [t for t in self.tracked_tracks if t.state == TrackState.Tracked]

        for track in tracked_tracks_save:
            if track.state == TrackState.Tracked:
                self.tracked_tracks.append(track)

        track_pool = self.tracked_tracks + undetected_tracks + self.lost_tracks

        for track in track_pool:
            track.predict()

        if len(detections_high) > 0:
            dists = iou_distance(
                np.array([t.to_tlbr() for t in track_pool]),
                np.array([d.tlbr for d in detections_high])
            )

            matches, unmatched_tracks, unmatched_detections = linear_assignment(dists, thresh=self.match_thresh)

            for track_idx, det_idx in matches:
                track = track_pool[track_idx]
                det = detections_high[det_idx]
                self._update_track(track, det)
                if track.state == TrackState.Tracked:
                    activated_tracks.append(track)
                elif track.state == TrackState.Lost:
                    refind_tracks.append(track)

        for itrack in unmatched_tracks:
            track = track_pool[itrack]
            if track.state == TrackState.Tracked:
                track.mark_lost()
                lost_tracks.append(track)

        for idet in unmatched_detections:
            det = detections_high[idet]
            if det.confidence >= self.track_thresh:
                self.max_track_id += 1
                track = self._init_track(det, self.max_track_id)
                activated_tracks.append(track)

        for track in self.lost_tracks:
            if self.frame_id - track.last_appearance > self.lost_count_threshold:
                track.mark_removed()
                removed_tracks.append(track)

        self.tracked_tracks = [t for t in self.tracked_tracks if t.state == TrackState.Tracked]
        self.tracked_tracks = self._joint_tracks(self.tracked_tracks, activated_tracks)
        self.tracked_tracks = self._joint_tracks(self.tracked_tracks, refind_tracks)
        self.lost_tracks = self._sub_tracks(self.lost_tracks, activated_tracks + refind_tracks)
        self.lost_tracks.extend(lost_tracks)
        self.lost_tracks = self._sub_tracks(self.lost_tracks, removed_tracks)

        self.tracked_tracks = [t for t in self.tracked_tracks if t.tracklet_len >= 2]

        output_tracks = [t for t in self.tracked_tracks if t.is_activated]

        return output_tracks

    def _filter_detections(self, detections: List[Detection]) -> List[Detection]:
        """过滤低质量检测"""
        filtered = []
        for det in detections:
            bbox = det.tlbr
            area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
            if area < self.min_box_area:
                continue
            aspect_ratio = (bbox[2] - bbox[0]) / max(1e-6, (bbox[3] - bbox[1]))
            if aspect_ratio < self.aspect_ratio_thresh or aspect_ratio > 1 / self.aspect_ratio_thresh:
                continue
            filtered.append(det)
        return filtered

    def _init_track(self, detection: Detection, track_id: int) -> Track:
        """初始化新跟踪"""
        mean, covariance = self.kalman_filter.initiate(detection.to_xyah()[:4])
        track = Track(
            track_id=track_id,
            mean=mean,
            covariance=covariance,
            state=TrackState.New,
            is_activated=False,
            tracklet_len=0,
            age=0,
            features=[],
            curr_feature=detection.feature,
            last_appearance=self.frame_id,
        )
        return track

    def _update_track(self, track: Track, detection: Detection):
        """更新跟踪状态"""
        mean, covariance = self.kalman_filter.update(track.mean, track.covariance, detection.to_xyah()[:4])
        track.mean = mean
        track.covariance = covariance
        track.tracklet_len += 1
        track.state = TrackState.Tracked
        track.is_activated = True
        track.last_appearance = self.frame_id

        if detection.feature is not None:
            track.features.append(detection.feature)
            if len(track.features) > 30:
                track.features.pop(0)
            track.curr_feature = detection.feature

    def _joint_tracks(self, tracks_a: List[Track], tracks_b: List[Track]) -> List[Track]:
        """合并跟踪列表"""
        exists = {t.track_id for t in tracks_a}
        result = list(tracks_a)
        for t in tracks_b:
            if t.track_id not in exists:
                exists.add(t.track_id)
                result.append(t)
        return result

    def _sub_tracks(self, tracks_a: List[Track], tracks_b: List[Track]) -> List[Track]:
        """从tracks_a中移除tracks_b"""
        track_ids_b = {t.track_id for t in tracks_b}
        return [t for t in tracks_a if t.track_id not in track_ids_b]


def create_detections(detections_dict, feature_dim=512):
    """从检测结果创建Detection对象"""
    from ..inference.pipeline import DetectionResult
    results = []
    for det in detections_dict:
        if isinstance(det, Detection):
            results.append(det)
        elif isinstance(det, dict):
            tlbr = det.get('boxes', np.zeros(4))
            confidence = det.get('scores', 0.0)
            feature = det.get('feature', None)
            if feature is None and feature_dim > 0:
                feature = np.random.randn(feature_dim).astype(np.float32)
            results.append(Detection(tlbr=tlbr, confidence=confidence, feature=feature))
        else:
            tlbr = det.bbox
            confidence = det.confidence
            feature = np.random.randn(feature_dim).astype(np.float32) if feature_dim > 0 else None
            results.append(Detection(tlbr=tlbr, confidence=confidence, feature=feature))
    return results
