"""
工业相机GigE Vision驱动
支持海康威视/大华等GigE相机
"""

import cv2
import numpy as np
import threading
import time
from queue import Queue
from dataclasses import dataclass
from typing import Optional, Callable
import yaml


@dataclass
class CameraConfig:
    ip: str = "192.168.1.100"
    port: int = 50000
    width: int = 1920
    height: int = 1080
    fps: int = 30
    pixel_format: str = "BGR8"
    trigger_mode: str = "external"
    exposure_time: int = 10000
    gain: float = 1.0


class GigECamera:
    def __init__(self, config: CameraConfig):
        self.config = config
        self.capture: Optional[cv2.VideoCapture] = None
        self.is_running = False
        self.frame_queue: Queue = Queue(maxsize=30)
        self.thread: Optional[threading.Thread] = None
        
    def connect(self) -> bool:
        """连接GigE相机"""
        # 方式1: 直接使用OpenCV读取网络流 (海康/大华通用)
        # rtsp://用户名:密码@IP:端口/streaming/channels/101
        rtsp_url = f"rtsp://{self.config.ip}/Streaming/Channels/101"
        
        # 尝试RTSP连接
        self.capture = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
        
        if not self.capture.isOpened():
            # 尝试直接IP连接 (某些相机支持)
            self.capture = cv2.VideoCapture(f"http://{self.config.ip}/live", cv2.CAP_FFMPEG)
        
        if not self.capture.isOpened():
            # 尝试GigE虚拟设备 (使用OpenCV的V4L2后端)
            self.capture = cv2.VideoCapture(self.config.ip, cv2.CAP_V4L2)
            
        if not self.capture.isOpened():
            # 模拟模式 (开发测试用)
            print("[Warning] 无法连接真实相机，使用模拟模式")
            return False
            
        # 设置分辨率
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
        self.capture.set(cv2.CAP_PROP_FPS, self.config.fps)
        
        return True
    
    def start(self):
        """启动采集线程"""
        if self.is_running:
            return
            
        self.is_running = True
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()
        
    def stop(self):
        """停止采集"""
        self.is_running = False
        if self.thread:
            self.thread.join(timeout=2.0)
        if self.capture:
            self.capture.release()
            
    def _capture_loop(self):
        """采集循环"""
        while self.is_running:
            if self.capture and self.capture.isOpened():
                ret, frame = self.capture.read()
                if ret:
                    if not self.frame_queue.full():
                        self.frame_queue.put((frame, time.time()))
                else:
                    time.sleep(0.001)
            else:
                # 模拟模式：生成测试图像
                frame = self._generate_test_frame()
                if not self.frame_queue.full():
                    self.frame_queue.put((frame, time.time()))
                time.sleep(1.0 / self.config.fps)
                
    def _generate_test_frame(self) -> np.ndarray:
        """生成测试图像"""
        frame = np.zeros((self.config.height, self.config.width, 3), dtype=np.uint8)
        # 添加时间戳文字
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(frame, timestamp, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        return frame
    
    def read(self) -> Optional[tuple]:
        """读取一帧"""
        if not self.frame_queue.empty():
            return self.frame_queue.get()
        return None
    
    def get_fps(self) -> float:
        """获取当前FPS"""
        if self.capture:
            return self.capture.get(cv2.CAP_PROP_FPS)
        return 0.0


class CameraManager:
    """相机管理器 - 支持多相机"""
    
    def __init__(self, config_path: str = "config/camera_config.yaml"):
        self.cameras: dict[str, GigECamera] = {}
        self.config = self._load_config(config_path)
        
    def _load_config(self, config_path: str) -> dict:
        """加载配置文件"""
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            print(f"[Warning] 配置文件 {config_path} 不存在，使用默认配置")
            return {"camera": CameraConfig().__dict__}
    
    def add_camera(self, name: str, config: CameraConfig = None) -> GigECamera:
        """添加相机"""
        if config is None:
            cam_cfg = self.config.get('camera', {})
            config = CameraConfig(**cam_cfg)
        
        camera = GigECamera(config)
        self.cameras[name] = camera
        return camera
    
    def start_all(self):
        """启动所有相机"""
        for camera in self.cameras.values():
            camera.start()
            
    def stop_all(self):
        """停止所有相机"""
        for camera in self.cameras.values():
            camera.stop()
    
    def read_all(self) -> dict:
        """读取所有相机帧"""
        frames = {}
        for name, camera in self.cameras.items():
            frame_data = camera.read()
            if frame_data:
                frames[name] = frame_data
        return frames


def demo():
    """演示代码"""
    # 创建相机
    camera = GigECamera(CameraConfig())
    
    # 连接
    camera.connect()
    
    # 启动
    camera.start()
    
    # 读取10帧
    for i in range(10):
        frame_data = camera.read()
        if frame_data:
            frame, timestamp = frame_data
            print(f"Frame {i}: {frame.shape}, timestamp={timestamp}")
            cv2.imshow("Camera", frame)
            cv2.waitKey(33)
    
    # 停止
    camera.stop()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    demo()
