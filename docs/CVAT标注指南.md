# CVAT 标注指南

本指南用于指导数据标注工作，为汽车复检AI系统准备训练数据。

---

## 1. CVAT 项目设置

### 1.1 安装与启动

```bash
# 使用Docker安装CVAT (推荐)
docker pull opencv/cvat
docker run -d -p 8080:80 -v /cvat_data:/var/lib/cvat \
  opencv/cvat

# 访问 http://localhost:8080
```

### 1.2 创建项目

1. 登录CVAT后，点击 **Projects** → **Create New Project**
2. 设置项目名称: `汽车复检动作识别`
3. 添加标签 (Labels)

---

## 2. 标注任务配置

### 2.1 任务1: 人体姿态估计 (Body Pose)

**用途**: 训练 YOLOv8-Pose 模型

**标签配置**:
```
person (DLA_17_keypoint)
```

**COCO 17关键点定义**:
| ID | 名称 | 描述 |
|----|------|------|
| 0 | nose | 鼻子 |
| 1 | left_eye | 左眼 |
| 2 | right_eye | 右眼 |
| 3 | left_ear | 左耳 |
| 4 | right_ear | 右耳 |
| 5 | left_shoulder | 左肩 |
| 6 | right_shoulder | 右肩 |
| 7 | left_elbow | 左肘 |
| 8 | right_elbow | 右肘 |
| 9 | left_wrist | 左手腕 |
| 10 | right_wrist | 右手腕 |
| 11 | left_hip | 左髋 |
| 12 | right_hip | 右髋 |
| 13 | left_knee | 左膝 |
| 14 | right_knee | 右膝 |
| 15 | left_ankle | 左踝 |
| 16 | right_ankle | 右踝 |

**标注要求**:
- 使用 CVAT 的 **Skeleton** 标注模式
- 每个 Person 标注全身17个关键点
- 可见点: `v=2` (完全可见)
- 遮挡点: `v=1` (被遮挡但可推断)
- 不可见点: `v=0` (不可见)
- 绘制: 先画bbox，再画关键点

### 2.2 任务2: 手部姿态估计 (Hand Pose)

**用途**: 训练 RTMPose 手部模型

**标签配置**:
```
hand (21_keypoints)
```

**手部21关键点定义**:
| ID | 名称 | 描述 |
|----|------|------|
| 0 | wrist | 腕关节 |
| 1 | thumb_mcp | 拇指掌指关节 |
| 2 | thumb_pip | 拇指近端指间关节 |
| 3 | thumb_dip | 拇指远端指间关节 |
| 4 | thumb_tip | 拇指指尖 |
| 5 | index_mcp | 食指掌指关节 |
| 6 | index_pip | 食指近端指间关节 |
| 7 | index_dip | 食指远端指间关节 |
| 8 | index_tip | 食指尖 |
| 9 | middle_mcp | 中指掌指关节 |
| 10 | middle_pip | 中指近端指间关节 |
| 11 | middle_dip | 中指远端指间关节 |
| 12 | middle_tip | 中指尖 |
| 13 | ring_mcp | 无名指掌指关节 |
| 14 | ring_pip | 无名指近端指间关节 |
| 15 | ring_dip | 无名指远端指间关节 |
| 16 | ring_tip | 无名指尖 |
| 17 | pinky_mcp | 小指掌指关节 |
| 18 | pinky_pip | 小指近端指间关节 |
| 19 | pinky_dip | 小指远端指间关节 |
| 20 | pinky_tip | 小指尖 |

**标注要求**:
- 从人体姿态任务中裁剪出手部ROI区域进行标注
- 手掌朝镜头时需要标注手背关键点
- 需要覆盖多种持握姿态

### 2.3 任务3: 动作分类 (Action Recognition)

**用途**: 训练 TSM-ResNet50 时序动作模型

**标签配置**:
```
take_material (annotation)
inspect_mark (annotation)
insert_bolt (annotation)
tighten_bolt (annotation)
idle (annotation)
```

**动作定义**:
| 动作 | 描述 | 典型时长 |
|------|------|----------|
| take_material | 取料 (从料盒取工件) | 1-3秒 |
| inspect_mark | 划线确认 (目视检查+划线) | 2-5秒 |
| insert_bolt | 上螺栓 (插入螺栓) | 1-2秒 |
| tighten_bolt | 拧紧 (使用扳手拧紧) | 2-4秒 |
| idle | 空闲 (无操作) | 不限 |

**标注要求**:
- 使用 **Annotations** → **Create object** → **Annotation** 模式
- 在时间轴上选择动作起止帧
- 每个动作片段作为一个 annotation
- 确保覆盖所有动作变体

---

## 3. 数据导出

### 3.1 导出格式

CVAT支持多种导出格式，推荐使用以下格式:

1. **COCO Keypoints** (人体/手部姿态)
   - 格式: JSON
   - 适用于: YOLOv8-Pose, RTMPose

2. **CVAT Video** (动作分类)
   - 格式: XML
   - 适用于: TSM-ResNet50

### 3.2 导出步骤

1. 进入任务页面
2. 点击 **Export** 按钮
3. 选择格式: `COCO Keypoints 1.0` 或 `CVAT for video 1.1`
4. 下载保存

### 3.3 导出后数据存放

```
data/
├── annotations/
│   ├── body_pose_train.json   # 人体姿态训练集
│   ├── body_pose_val.json     # 人体姿态验证集
│   ├── hand_pose_train.json   # 手部姿态训练集
│   └── action_train.xml       # 动作分类训练集
```

---

## 4. 质量控制

### 4.1 标注检查清单

- [ ] 所有可见关键点已标注
- [ ] 遮挡关键点位置合理推断
- [ ] 关键点顺序正确
- [ ] 动作边界准确
- [ ] 无遗漏帧

### 4.2 交叉验证

- 随机抽取10%样本进行二次标注
- 计算标注一致性 (IoU > 0.8 为合格)

---

## 5. 数据量要求

| 任务 | 最小样本量 | 推荐样本量 |
|------|-----------|------------|
| 人体姿态 | 5000张 | 10000张 |
| 手部姿态 | 3000张 | 5000张 |
| 动作分类 | 1000序列 | 2000序列 |

---

## 6. 注意事项

1. **标注工具**: 使用CVAT的快捷键加速标注
   - `N`: 下一帧
   - `P`: 上一帧
   - `Space`: 播放/暂停
   - `Ctrl+D`: 复制上一帧标注

2. **数据多样性**: 确保采集数据包含:
   - 不同光照条件
   - 不同工人
   - 不同动作变体
   - 遮挡场景

3. **隐私保护**: 如涉及人员面部，可选择性模糊处理
