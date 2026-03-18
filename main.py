"""
汽车复检AI视觉系统 - 主入口
"""

import time
import signal
import sys
import cv2
import numpy as np

from scripts.camera_driver import GigECamera, CameraConfig
from inference.pipeline import InferencePipeline
from sop.fsm import ComplianceChecker, Alert


class AutoReinspectionSystem:
    """汽车复检AI视觉系统"""
    
    def __init__(self):
        self.running = False
        
        # 初始化组件
        print("[System] 初始化组件...")
        
        # 相机
        self.camera = GigECamera(CameraConfig())
        
        # 推理流水线
        self.pipeline = InferencePipeline("config/model_config.yaml")
        
        # 合规检查器
        self.compliance = ComplianceChecker("config/sop_config.yaml")
        
        # 注册告警回调
        self.compliance.fsm.add_alert_callback(self._on_alert)
        
    def start(self):
        """启动系统"""
        print("[System] 启动系统...")
        
        # 连接相机
        if not self.camera.connect():
            print("[Warning] 相机连接失败，使用模拟模式")
        
        # 启动相机
        self.camera.start()
        
        self.running = True
        
        # 注册信号处理
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
        print("[System] 系统运行中...")
        
        # 主循环
        self._main_loop()
        
    def stop(self):
        """停止系统"""
        print("[System] 停止系统...")
        self.running = False
        self.camera.stop()
        
        # 打印统计
        stats = self.pipeline.get_stats()
        print(f"[System] Pipeline统计: {stats}")
        
        compliance_stats = self.compliance.fsm.get_stats()
        print(f"[System] 合规统计: {compliance_stats}")
        
    def _signal_handler(self, signum, frame):
        """信号处理"""
        print(f"\n[System] 收到信号 {signum}，退出...")
        self.stop()
        sys.exit(0)
        
    def _on_alert(self, alert: Alert):
        """告警回调"""
        # 可扩展：发送到监控系统、蜂鸣器等
        print(f"[ALERT] track_id={alert.track_id}, type={alert.alert_type.name}")
        
    def _main_loop(self):
        """主循环"""
        while self.running:
            # 读取帧
            frame_data = self.camera.read()
            
            if frame_data is None:
                time.sleep(0.001)
                continue
                
            frame, timestamp = frame_data
            
            # 推理
            output = self.pipeline.process(frame)
            
            # 合规检查
            result = self.compliance.check(output)
            
            # 可视化 (可选)
            if self.compliance.fsm.video_config.get('display_enabled', False):
                self._visualize(frame, result)
            
            # 显示性能
            if output.frame_id % 30 == 0:
                stats = self.pipeline.get_stats()
                print(f"[System] FPS: {stats.get('fps', 0):.1f}, Latency: {stats.get('avg_latency_ms', 0):.1f}ms")
                
    def _visualize(self, frame: np.ndarray, result: dict):
        """可视化结果"""
        # 绘制检测框
        for track_id, worker_info in result.get('workers', {}).items():
            state = worker_info.get('state', 'UNKNOWN')
            color = (0, 255, 0) if worker_info.get('compliant', True) else (0, 0, 255)
            
            # 绘制状态文字
            cv2.putText(frame, f"Worker {track_id}: {state}", (10, 30 + track_id * 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        # 绘制告警
        for alert_info in result.get('alerts', []):
            msg = alert_info.get('message', '')
            cv2.putText(frame, f"ALERT: {msg}", (10, frame.shape[0] - 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        # 显示
        cv2.imshow("汽车复检AI视觉系统", frame)
        cv2.waitKey(1)


def main():
    """主函数"""
    system = AutoReinspectionSystem()
    system.start()


if __name__ == "__main__":
    main()
