"""
数据采集脚本
支持视频录制、触发同步、标注数据导出
"""

import cv2
import numpy as np
import os
import time
import json
from datetime import datetime
from pathlib import Path
from typing import Optional
import threading
from queue import Queue

from camera_driver import GigECamera, CameraConfig


class DataCollector:
    """数据采集器"""
    
    def __init__(self, output_dir: str = "data/raw"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.is_recording = False
        self.current_sequence_id = None
        self.frames_buffer = []
        self.max_buffer_size = 100  # 最大缓存帧数
        
        self.trigger_queue = Queue()
        
    def start_sequence(self, sequence_id: str = None) -> str:
        """开始一个新序列"""
        if sequence_id is None:
            sequence_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        self.current_sequence_id = sequence_id
        self.frames_buffer = []
        self.is_recording = True
        
        print(f"[DataCollector] 开始录制序列: {sequence_id}")
        return sequence_id
    
    def stop_sequence(self) -> dict:
        """停止当前序列并保存"""
        if not self.is_recording or self.current_sequence_id is None:
            return {"status": "not_recording"}
        
        self.is_recording = False
        
        # 保存视频
        output_path = self._save_video()
        
        # 生成元数据
        metadata = {
            "sequence_id": self.current_sequence_id,
            "frame_count": len(self.frames_buffer),
            "duration": len(self.frames_buffer) / 30.0,
            "output_path": str(output_path),
            "timestamp": datetime.now().isoformat()
        }
        
        # 保存元数据
        meta_path = output_path.with_suffix('.json')
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        
        print(f"[DataCollector] 序列 {self.current_sequence_id} 保存完成: {len(self.frames_buffer)} 帧")
        
        self.current_sequence_id = None
        self.frames_buffer = []
        
        return metadata
    
    def add_frame(self, frame: np.ndarray, timestamp: float = None):
        """添加一帧"""
        if timestamp is None:
            timestamp = time.time()
            
        # 始终保持最新帧在buffer中
        self.frames_buffer.append({
            "frame": frame.copy(),
            "timestamp": timestamp,
            "frame_id": len(self.frames_buffer)
        })
        
        # 限制buffer大小，保留最新帧
        if len(self.frames_buffer) > self.max_buffer_size:
            self.frames_buffer.pop(0)
    
    def _save_video(self) -> Path:
        """保存视频文件"""
        if not self.frames_buffer:
            return None
            
        # 创建输出目录
        seq_dir = self.output_dir / self.current_sequence_id
        seq_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存为视频
        output_path = seq_dir / "video.mp4"
        
        height, width = self.frames_buffer[0]["frame"].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(str(output_path), fourcc, 30, (width, height))
        
        for item in self.frames_buffer:
            writer.write(item["frame"])
        
        writer.release()
        
        # 保存单独的帧 (用于标注)
        frames_dir = seq_dir / "frames"
        frames_dir.mkdir(exist_ok=True)
        
        for item in self.frames_buffer:
            frame_id = item["frame_id"]
            frame_path = frames_dir / f"frame_{frame_id:06d}.jpg"
            cv2.imwrite(str(frame_path), item["frame"])
        
        return output_path
    
    def add_trigger(self, trigger_data: dict):
        """添加触发数据"""
        self.trigger_queue.put({
            **trigger_data,
            "timestamp": time.time()
        })
    
    def get_triggers(self) -> list:
        """获取所有触发数据"""
        triggers = []
        while not self.trigger_queue.empty():
            triggers.append(self.trigger_queue.get())
        return triggers


class TriggerMonitor:
    """光电传感器触发监控"""
    
    def __init__(self, io_port: str = "/dev/gpio0", debounce_ms: int = 50):
        self.io_port = io_port
        self.debounce_ms = debounce_ms / 1000.0
        self.last_trigger_time = 0
        self.is_monitoring = False
        self.callbacks = []
        
    def add_callback(self, callback):
        """添加触发回调"""
        self.callbacks.append(callback)
        
    def start(self):
        """开始监控"""
        self.is_monitoring = True
        
    def stop(self):
        """停止监控"""
        self.is_monitoring = False
        
    def simulate_trigger(self):
        """模拟触发信号 (用于测试)"""
        current_time = time.time()
        
        # 防抖检查
        if current_time - self.last_trigger_time < self.debounce_ms:
            return False
        
        self.last_trigger_time = current_time
        
        # 触发回调
        for callback in self.callbacks:
            callback({
                "trigger_id": int(current_time * 1000),
                "sensor": "photoelectric"
            })
        
        return True


def collect_data_demo():
    """数据采集演示"""
    # 初始化相机
    camera = GigECamera(CameraConfig())
    camera.connect()
    camera.start()
    
    # 初始化采集器
    collector = DataCollector("data/raw")
    
    # 初始化触发监控
    trigger_monitor = TriggerMonitor()
    trigger_monitor.add_callback(lambda t: collector.start_sequence())
    trigger_monitor.start()
    
    # 采集循环
    sequence_active = False
    frame_count = 0
    max_frames = 300  # 每个序列最多300帧
    
    print("开始数据采集... 按 'q' 退出, 按 's' 手动开始/停止序列")
    
    while True:
        frame_data = camera.read()
        if frame_data:
            frame, timestamp = frame_data
            
            # 显示
            cv2.putText(frame, f"Recording: {sequence_active}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255) if sequence_active else (0, 255, 0), 2)
            cv2.putText(frame, f"Frames: {frame_count}", (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.imshow("Data Collection", frame)
            
            # 录制
            if sequence_active:
                collector.add_frame(frame, timestamp)
                frame_count += 1
                
                # 自动停止
                if frame_count >= max_frames:
                    collector.stop_sequence()
                    sequence_active = False
                    frame_count = 0
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                if sequence_active:
                    collector.stop_sequence()
                    sequence_active = False
                    frame_count = 0
                else:
                    collector.start_sequence()
                    sequence_active = True
                    frame_count = 0
    
    # 清理
    camera.stop()
    trigger_monitor.stop()
    cv2.destroyAllWindows()
    
    print("数据采集完成")


if __name__ == "__main__":
    collect_data_demo()
