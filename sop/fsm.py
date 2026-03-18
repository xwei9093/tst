"""
SOP业务逻辑层 - FSM状态机
实现作业流程合规检测
"""

import time
import yaml
from enum import Enum
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Callable
from collections import deque


class WorkState(Enum):
    """工作状态"""
    IDLE = "IDLE"
    STEP1_TAKE = "STEP1_TAKE"
    STEP2_INSPECT = "STEP2_INSPECT"
    STEP3_ASSEMBLE = "STEP3_ASSEMBLE"
    COMPLETE = "COMPLETE"


class AlertType(Enum):
    """告警类型"""
    MISSED_ACTION = 1       # 漏检动作
    SEQUENCE_ERROR = 2       # 顺序错误
    TIMEOUT = 3              # 超时
    TRACKING_LOST = 4        # 跟踪丢失


@dataclass
class Alert:
    """告警"""
    alert_type: AlertType
    track_id: int
    message: str
    timestamp: float
    state: WorkState
    action: str


@dataclass
class WorkerStatus:
    """工人状态"""
    track_id: int
    current_state: WorkState = WorkState.IDLE
    state_entry_time: float = 0.0
    last_action: str = "idle"
    action_history: List[str] = field(default_factory=list)
    consecutive_errors: int = 0
    is_compliant: bool = True


class SOPStateMachine:
    """SOP状态机 - 作业流程合规检测"""
    
    def __init__(self, config_path: str = "config/sop_config.yaml"):
        # 加载配置
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        self.fsm_config = config['fsm']
        self.alerts_config = config['alerts']
        self.video_config = config['video']
        self.logging_config = config['logging']
        
        # 状态转换映射
        self.transitions = self._build_transition_map()
        
        # 工人状态管理
        self.workers: Dict[int, WorkerStatus] = {}
        
        # 告警回调
        self.alert_callbacks: List[Callable] = []
        
        # 告警历史
        self.alert_history: deque = deque(maxlen=1000)
        
        # 统计
        self.stats = {
            "total_sequences": 0,
            "compliant_count": 0,
            "violation_count": 0,
            "alerts_by_type": {t: 0 for t in AlertType}
        }
        
    def _build_transition_map(self) -> Dict[WorkState, Dict[str, tuple]]:
        """构建状态转换映射"""
        transitions = {}
        
        for state_name, state_config in self.fsm_config['transitions'].items():
            state = WorkState(state_name)
            transitions[state] = {}
            
            if isinstance(state_config, list):
                for trans in state_config:
                    action = trans['trigger']
                    next_state = WorkState(trans['next'])
                    timeout = trans.get('timeout_ms', 5000)
                    transitions[state][action] = (next_state, timeout)
                    
        return transitions
    
    def register_worker(self, track_id: int):
        """注册新工人"""
        if track_id not in self.workers:
            self.workers[track_id] = WorkerStatus(
                track_id=track_id,
                state_entry_time=time.time()
            )
            print(f"[FSM] 注册新工人: track_id={track_id}")
    
    def add_alert_callback(self, callback: Callable):
        """添加告警回调"""
        self.alert_callbacks.append(callback)
    
    def process_action(self, track_id: int, action: str, confidence: float = 1.0) -> Dict:
        """
        处理动作输入
        返回: {"status": "ok"/"alert"/"complete", "state": ..., "alert": ...}
        """
        # 注册新工人
        if track_id not in self.workers:
            self.register_worker(track_id)
        
        worker = self.workers[track_id]
        
        # 检查状态转换
        current_state = worker.current_state
        
        if current_state not in self.transitions:
            return {"status": "error", "message": f"未知状态: {current_state}"}
        
        state_transitions = self.transitions[current_state]
        
        # 检查动作是否匹配
        if action in state_transitions:
            # 合法转换
            next_state, timeout = state_transitions[action]
            
            # 更新状态
            worker.current_state = next_state
            worker.state_entry_time = time.time()
            worker.action_history.append(action)
            worker.last_action = action
            worker.consecutive_errors = 0
            
            # 检查是否完成
            if next_state == WorkState.COMPLETE:
                self._on_sequence_complete(track_id)
                
            return {
                "status": "ok",
                "state": next_state.value,
                "action": action,
                "compliant": True
            }
        else:
            # 非法转换 - 顺序错误
            if action != "idle":
                worker.consecutive_errors += 1
                
                # 触发告警
                alert = Alert(
                    alert_type=AlertType.SEQUENCE_ERROR,
                    track_id=track_id,
                    message=f"顺序错误: 在{current_state.value}状态下收到{action}",
                    timestamp=time.time(),
                    state=current_state,
                    action=action
                )
                self._handle_alert(alert)
                
                return {
                    "status": "alert",
                    "alert_type": "SEQUENCE_ERROR",
                    "message": alert.message,
                    "compliant": False
                }
            
            return {"status": "ok", "state": current_state.value, "compliant": True}
    
    def check_timeout(self, track_id: int) -> Optional[Alert]:
        """检查超时"""
        if track_id not in self.workers:
            return None
            
        worker = self.workers[track_id]
        elapsed = time.time() - worker.state_entry_time
        
        if worker.current_state not in self.transitions:
            return None
            
        # 获取当前状态的超时设置
        state_config = self.fsm_config['transitions'].get(worker.current_state.value, [])
        
        for trans in state_config:
            timeout_ms = trans.get('timeout_ms', 5000)
            if elapsed * 1000 > timeout_ms:
                # 触发超时告警
                alert = Alert(
                    alert_type=AlertType.TIMEOUT,
                    track_id=track_id,
                    message=f"超时: 在{worker.current_state.value}状态超过{timeout_ms}ms",
                    timestamp=time.time(),
                    state=worker.current_state,
                    action=worker.last_action
                )
                self._handle_alert(alert)
                return alert
                
        return None
    
    def check_missed_action(self, track_id: int, expected_action: str) -> Optional[Alert]:
        """检查漏检动作"""
        if track_id not in self.workers:
            return None
            
        worker = self.workers[track_id]
        
        # 如果在IDLE状态但期望有动作
        if worker.current_state == WorkState.IDLE and expected_action != "idle":
            threshold = self.alerts_config['missed_action_threshold']
            
            if worker.consecutive_errors >= threshold:
                alert = Alert(
                    alert_type=AlertType.MISSED_ACTION,
                    track_id=track_id,
                    message=f"漏检: 连续{threshold}次未检测到{expected_action}",
                    timestamp=time.time(),
                    state=worker.current_state,
                    action="none"
                )
                self._handle_alert(alert)
                return alert
                
        return None
    
    def _on_sequence_complete(self, track_id: int):
        """序列完成"""
        self.stats["total_sequences"] += 1
        self.stats["compliant_count"] += 1
        
        if track_id in self.workers:
            worker = self.workers[track_id]
            worker.current_state = WorkState.IDLE
            worker.state_entry_time = time.time()
            worker.action_history.clear()
            
        print(f"[FSM] 序列完成: track_id={track_id}, 总计: {self.stats['total_sequences']}")
    
    def _handle_alert(self, alert: Alert):
        """处理告警"""
        self.alert_history.append(alert)
        self.stats["violation_count"] += 1
        self.stats["alerts_by_type"][alert.alert_type] += 1
        
        if alert.track_id in self.workers:
            self.workers[alert.track_id].is_compliant = False
            
        # 触发回调
        for callback in self.alert_callbacks:
            try:
                callback(alert)
            except Exception as e:
                print(f"[FSM] 告警回调异常: {e}")
                
        print(f"[ALERT] {alert.alert_type.name}: {alert.message}")
    
    def get_worker_state(self, track_id: int) -> Optional[WorkState]:
        """获取工人当前状态"""
        if track_id in self.workers:
            return self.workers[track_id].current_state
        return None
    
    def get_compliance_status(self, track_id: int) -> bool:
        """获取合规状态"""
        if track_id in self.workers:
            return self.workers[track_id].is_compliant
        return True
    
    def reset_worker(self, track_id: int):
        """重置工人状态"""
        if track_id in self.workers:
            self.workers[track_id] = WorkerStatus(
                track_id=track_id,
                state_entry_time=time.time()
            )
    
    def get_stats(self) -> Dict:
        """获取统计信息"""
        return {
            **self.stats,
            "active_workers": len(self.workers),
            "compliance_rate": self.stats["compliant_count"] / max(1, self.stats["total_sequences"])
        }
    
    def get_alerts(self, limit: int = 10) -> List[Alert]:
        """获取最近告警"""
        return list(self.alert_history)[-limit:]


class ComplianceChecker:
    """合规检查器 - 整合pipeline和FSM"""
    
    def __init__(self, config_path: str = "config/sop_config.yaml"):
        self.fsm = SOPStateMachine(config_path)
        
    def check(self, pipeline_output) -> Dict:
        """
        检查合规性
        pipeline_output: InferencePipeline的输出
        """
        results = {
            "frame_id": pipeline_output.frame_id,
            "timestamp": pipeline_output.timestamp,
            "workers": {},
            "alerts": [],
            "compliant": True
        }
        
        # 遍历所有检测到的动作
        for track_id, action_result in pipeline_output.actions.items():
            # 注册工人
            self.fsm.register_worker(track_id)
            
            # 处理动作
            action = action_result.action_name
            confidence = action_result.confidence
            
            # 只有高置信度才处理
            if confidence > 0.7:
                result = self.fsm.process_action(track_id, action, confidence)
                
                results["workers"][track_id] = {
                    "state": result.get("state", "UNKNOWN"),
                    "action": action,
                    "confidence": confidence,
                    "compliant": result.get("compliant", True)
                }
                
                if result.get("status") == "alert":
                    results["alerts"].append(result)
                    results["compliant"] = False
            else:
                # 低置信度，检查超时
                timeout_alert = self.fsm.check_timeout(track_id)
                if timeout_alert:
                    results["alerts"].append({
                        "type": "TIMEOUT",
                        "message": timeout_alert.message
                    })
                    results["compliant"] = False
        
        return results


def demo():
    """演示"""
    # 创建FSM
    fsm = SOPStateMachine()
    
    # 添加告警回调
    def on_alert(alert: Alert):
        print(f"  >> 告警: {alert.message}")
        
    fsm.add_alert_callback(on_alert)
    
    # 模拟工人1的正常操作流程
    print("=== 工人1: 正常流程 ===")
    worker1 = 1
    
    # IDLE -> take_material -> STEP1_TAKE
    result = fsm.process_action(worker1, "take_material")
    print(f"动作: take_material -> {result}")
    
    # STEP1_TAKE -> inspect_mark -> STEP2_INSPECT  
    result = fsm.process_action(worker1, "inspect_mark")
    print(f"动作: inspect_mark -> {result}")
    
    # STEP2_INSPECT -> insert_bolt -> STEP3_ASSEMBLE
    result = fsm.process_action(worker1, "insert_bolt")
    print(f"动作: insert_bolt -> {result}")
    
    # STEP3_ASSEMBLE -> tighten_bolt -> COMPLETE
    result = fsm.process_action(worker1, "tighten_bolt")
    print(f"动作: tighten_bolt -> {result}")
    
    # COMPLETE -> idle -> IDLE
    result = fsm.process_action(worker1, "idle")
    print(f"动作: idle -> {result}")
    
    print(f"\n统计: {fsm.get_stats()}")
    
    # 模拟工人2的错误流程
    print("\n=== 工人2: 错误流程 ===")
    worker2 = 2
    
    result = fsm.process_action(worker2, "insert_bolt")  # 错误：应该先take_material
    print(f"动作: insert_bolt -> {result}")
    
    print(f"\n告警列表: {len(fsm.get_alerts())}条")
    for alert in fsm.get_alerts(3):
        print(f"  - {alert.message}")


if __name__ == "__main__":
    demo()
