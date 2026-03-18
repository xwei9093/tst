# AGENTS.md - AI Vision Auto-Reinspection System

## Project Overview

Industrial AI vision system for automotive steering knuckle/control arm re-inspection. Real-time detection of 2 workers' action sequences (take material → mark inspection → bolt insertion) with compliance checking.

## Build, Lint, and Test Commands

### Installation
```bash
pip install -r requirements.txt
```

### Running the Application
```bash
python main.py                    # Main entry point
python scripts/camera_driver.py   # Camera driver demo
python scripts/collect_data.py    # Data collection
```

### Testing
```bash
pytest                              # Run all tests
pytest tests/test_pipeline.py       # Run single test file
pytest tests/test_pipeline.py::test_body_detector  # Run single test
pytest -v                           # Verbose output
pytest --cov=. --cov-report=html    # With coverage
```

### Code Quality
```bash
black .     # Format code
ruff check .  # Lint code
mypy .      # Type checking
```

## Code Style Guidelines

### General Rules
- **Language**: Chinese comments/docstrings
- **Indentation**: 4 spaces (no tabs)
- **Line length**: Max 120 characters
- **File encoding**: UTF-8

### Imports (order: stdlib → third-party → local)
```python
import time
import threading
from queue import Queue

import cv2
import numpy as np
import yaml

from inference.pipeline import InferencePipeline
from sop.fsm import SOPStateMachine
```

### Naming Conventions
| Element | Convention | Example |
|---------|------------|---------|
| Classes | PascalCase | `GigECamera`, `InferencePipeline` |
| Functions/methods | snake_case | `connect()`, `_capture_loop()` |
| Variables | snake_case | `frame_queue`, `track_id` |
| Constants | UPPER_SNAKE | `MAX_BUFFER_SIZE` |
| Private members | Leading underscore | `_internal_method` |
| Dataclasses | PascalCase | `CameraConfig`, `DetectionResult` |

### Type Hints
Always use type hints. Use `Optional`, `Union`, and `Callable`:
```python
def connect(self) -> bool: ...
def process(self, frame: np.ndarray) -> PipelineOutput: ...
def read(self) -> Optional[tuple]: ...
def load_config(self, config_path: str | None = None) -> dict: ...
```

### Dataclasses & Error Handling
```python
@dataclass
class DetectionResult:
    bbox: List[float]
    confidence: float
    keypoints: np.ndarray
    track_id: int = -1

def _load_config(self, config_path: str) -> dict:
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        print(f"[Warning] 配置文件 {config_path} 不存在，使用默认配置")
        return {}
```

### Logging
Use `print` with brackets: `print(f"[ModuleName] 消息: {var}")`

### Class Structure
Public methods → Private methods. Use `@dataclass` for data structures.

### Configuration Files
- YAML format in `config/` directory
- Keys: lowercase with underscores

### Threading
Always use daemon threads: `threading.Thread(target=func, daemon=True)`

### Video/Image Processing
Use `cv2` and NumPy with explicit dtype: `np.zeros((h, w, 3), dtype=np.uint8)`

## Project Structure
```
汽车复检/
├── config/          # YAML configs
├── docs/            # Documentation
├── inference/       # Core pipeline
├── models/          # Model implementations (body_pose, hand_pose, tracking, temporal)
├── scripts/         # Tools (camera_driver, collect_data)
├── sop/             # Business logic (FSM)
├── tests/           # Unit tests
├── main.py          # Entry point
└── requirements.txt
```

## Key Patterns

### Backend Pattern (ONNX/TensorRT)
```python
class ONNXRuntimeBackend:
    def __init__(self, model_path: str, providers: List[str] = None): ...

class TensorRTBackend:
    def __init__(self, engine_path: str): ...
```

### Callback Pattern
```python
def add_alert_callback(self, callback: Callable): self.alert_callbacks.append(callback)
def _handle_alert(self, alert: Alert):
    for cb in self.alert_callbacks: cb(alert)
```

### Queue Pattern (Thread Safety)
```python
self.frame_queue: Queue = Queue(maxsize=30)
def read(self) -> Optional[tuple]:
    if not self.frame_queue.empty(): return self.frame_queue.get()
    return None
```

## Testing Guidelines
```python
import pytest
import numpy as np
from inference.pipeline import BodyPoseDetector

class TestBodyPoseDetector:
    def test_detect_returns_list(self):
        detector = BodyPoseDetector(...)
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        result = detector.detect(frame)
        assert isinstance(result, list)
```
