# 能量机关检测项目 · 交接文档

> 给接手者（人或 AI）：读完这份文档就能继续工作。
> 项目位于 `D:\yolo`，数据位于 `D:\datasets\energy_rune`。

---

## 1. 项目目标

识别 RoboMaster **能量机关**上**正在发光的扇叶**，输出：

1. 发光扇叶的检测框
2. 阵营（蓝方 / 红方）
3. 机关旋转中心与半径（用于画基准圆）

数据来自「福建师范大学第一届 RoboMaster 校内赛视觉挑战赛」公开数据集，共 16 段视频。

---

## 2. 环境

| 项目 | 值 |
|---|---|
| Python | `D:\envs\yolo\Scripts\python.exe`（venv，必须用全路径） |
| Python 版本 | 3.12 |
| ultralytics | 8.4.218 |
| torch | 2.14.1+cu130 |
| GPU | RTX 5070 Laptop 8 GB（sm_120） |
| CUDA | 13.0 |
| ffmpeg | 通过 `imageio-ffmpeg` 提供（已装在该 venv） |
| 系统 | Windows 11，PowerShell 5.1（注意 GBK 编码问题） |

**重要**：PowerShell 5.1 读写 UTF-8 中文会乱码，脚本里一律用英文或写 UTF-8 BOM；Python 脚本内部统一 `encoding="utf-8"`。

---

## 3. 数据布局

```
D:\datasets\energy_rune\
├── raw\              16 段原始 mp4（共 67 MB）
│                     命名如 12_cd80....mp4，前缀是片段号 01~16
├── frames2\          2131 张抽帧 jpg（每 2 帧取 1）
│                     命名如 00000_c01_f0000.jpg
│                     = 全局序号_片段_源帧号
├── labels2\          1896 个 YOLO 标注（原始标注，框偏左上）
├── labels2_aligned\  同上，但框中心已投影到基准圆上（对齐版）
├── labels_center\    机关中心人工标注（118 帧，clip01/02）
├── yolo3\            由 labels2_aligned 生成的数据集（train 1546 / val 350）
├── yolo_pose2_aligned\  双关键点 pose 数据集
└── rune_circle_per_clip.json   每段的圆心与半径标定表
```

### 片段阵营划分

| 蓝方 | 红方 |
|---|---|
| 01, 02, 04, 05, 10, 11, 13, 14 | 03, 06, 07, 08, 09, 12, 15, 16 |

### 验证集划分（必须固定）

```
val = 片段 04, 12, 16
train = 其余 13 个片段
```

**按片段划分，不按帧划分**——同一段视频的相邻帧几乎一样，按帧分会导致数据泄漏。

---

## 4. 标注约定（关键！必须理解）

### 4.1 原标注有系统性偏差

`labels2` 里的框**不是**以发光环为中心，而是整体**偏左上约 (15, 19) px**（框宽约 75 px）。
实测：框中心到发光环中心的距离中位 31.8 px，只有 79% 的盘心落在框内。

这个偏差是**一致的**（不是随机噪声），所以模型学得很好，但视觉上"框是歪的"。

**这是本项目的核心痛点。** 之前多次尝试修复，详见第 7 节。

### 4.2 双类别

```
0 = blue  蓝方
1 = red   红方
```

### 4.3 标准 YOLO 检测格式

```
cls cx cy w h     # 全部归一化到 [0,1]
```

### 4.4 双关键点 pose 格式

```
cls cx cy w h  px1 py1 vis1  px2 py2 vis2
  └─ 框 ─┘      └ 扇叶中心 ┘   └ 机关中心 ┘
```

`kpt_shape: [2, 3]`，`vis = 2` 表示可见。

---

## 5. 模型版本与指标

所有模型在 `D:\yolo-runs\<name>\weights\best.pt`。

### 5.1 演进

| 版本 | 架构 | 标注 | 类别 | 验证 mAP50 | mAP50-95 | 说明 |
|---|---|---|---|---|---|---|
| v6 | yolo26n | labels2 | 单类 | 0.986 | 0.530 | 单类基线 |
| v7 | yolo26n@960 | labels2 | 单类 | 0.988 | 0.529 | 高分辨率无效 |
| v8 | yolo26n | labels2 | 双类 | 0.995 | 0.637 | **双类化，+0.107** |
| v9 | yolo26s | labels2 | 双类 | 0.995 | 0.633 | 大模型无效 |
| v10 | yolo26n | labels2 | 双类 | 0.985 | 0.701 | 补数据 |
| **v11** | **yolo26n** | **labels2** | **双类** | **0.985** | **0.707** | 原始标注最优 |
| v14 | yolo11n | labels2 | 双类 | 0.989 | 0.705 | 换架构无效 |
| v18 | yolo26n | **labels2_aligned** | 双类 | 0.984 | 0.626 | 对齐标注训练 |
| **v19** | **yolo26n-pose** | **labels2_aligned** | 双类+2kpt | 0.984 | 0.626 | **框 + 圆心 + 半径** |

> v18/v19 的 mAP 数值是在**对齐后的标注**上算的，与 v11 不可直接比较。
> 有意义的对比是"框是否套住发光盘"：v11 67% → v18 79%。

### 5.2 当前推荐

**v19**（`D:\yolo-runs\energy_v19_pose2_aligned\weights\best.pt`）

同时输出：检测框、扇叶中心、机关中心。

| 指标 | 值 |
|---|---|
| 框 mAP50-95 | 0.626（对齐基准） |
| 关键点 mAP50-95 | 0.985 |
| 机关中心预测误差 | **6.1 px**（中位，vs 人工标定） |
| 半径预测误差 | ≤ 3 px |

### 5.3 v19 的关键点定义

```
kpt0 = 该扇叶中心
kpt1 = 机关中心（旋转中心）
半径 R = |kpt1 - kpt0|（多个实例取中位）
```

---

## 6. 目录与脚本

```
D:\yolo\
├── scripts\                    所有代码
├── datasets\  → D:\datasets\energy_rune   （junction）
├── runs\      → D:\yolo-runs              （junction）
├── weights\   → D:\yolo-weights           （junction）
├── COMMANDS.md                 命令清单
├── FINAL_REPORT.md             阶段性总结
└── HANDOVER.md                 本文档
```

### 6.1 核心脚本

| 脚本 | 作用 |
|---|---|
| `scripts\config.py` | 集中路径配置，`BLADE_MODEL` 是默认模型 |
| `scripts\predict.py` | **主推理脚本**，含多种框校正模式 |
| `scripts\train.py` | 训练入口（支持检测/pose） |
| `scripts\prepare_dataset.py` | 从标注生成 YOLO 数据集 |
| `scripts\batch_all.py` | 16 段批量推理 + 总览图 |
| `scripts\server.py` | 标注工具（画框） |
| `scripts\circle_label_server.py` | 标注机关中心的小工具 |

### 6.2 圆相关脚本

| 脚本 | 作用 |
|---|---|
| `scripts\rune_circle.py` | 拟合基准圆（框中心 + 圆环校准） |
| `scripts\rune_circle_labeled.py` | 用人工标注的圆心生成视频 |
| `scripts\pose2_circle.py` | 用 v19 关键点画固定基准圆 |
| `scripts\align_labels_to_circle.py` | 把标注框投影到圆上，生成对齐版标注 |
| `scripts\make_pose2_dataset.py` | 生成双关键点数据集 |

### 6.3 诊断脚本

| 脚本 | 作用 |
|---|---|
| `scripts\audit_label_glow.py` | 查框内是否真有发光 |
| `scripts\audit_label_outliers.py` | 查框尺寸离群 |
| `scripts\compare_center_accuracy.py` | 比较框中心 / 关键点精度 |
| `scripts\test_preprocess.py` | 预处理对比实验 |

---

## 7. 已尝试且失败的方案（不要重复）

| 方案 | 结果 |
|---|---|
| 输入分辨率 960 / 1280 | 无提升，推理慢一倍 |
| yolo26s（4 倍参数） | 0.633，无提升 |
| yolo11n | 0.705，基本持平 |
| CLAHE / tophat 预处理 | tophat 掉 24% 检出 |
| 推理 TTA（`augment=True`） | 全量验证卡死，单图会重复框 |
| box 损失 7.5→12、mosaic 0.5→0.2 | 0.698，更差 |
| multi_scale 训练 | 显存打满，无法收敛 |
| 多模型集成（WBF） | +0.002，代价 3 倍推理 |
| 只修 103 个离群框 | **0.687，更差**（破坏一致性）|
| 全量框自动对齐到圆（旧版拟合） | **0.196，标注被毁**（红方拟合失败）|
| 漫水法定位扇叶盘 | 仅覆盖 29%，偏差 51 px |

### 关键教训

1. **标注一致性 > 单个框的绝对正确**。只修一部分框会制造矛盾信号。
2. **自动拟合圆心必须用可靠数据**。用模型框中心拟合会继承其系统性偏差。
3. **模型容量和分辨率都不是瓶颈**，标注质量才是。

---

## 8. 当前认知：偏移问题的完整解释

1. 原标注框中心相对真实发光盘**偏左上 (15~35) px**，且**高度一致**
2. 因此模型框中心落在一个**完美的圆**上（残差 0.3 px），但这个圆的圆心也被平移了
3. 半径不受平移影响 → **半径是准的**，圆心是偏的
4. 用人工标注的圆心替换后，圆就对了（clip01/02 已验证）
5. 用正确的圆把标注重投影后重训（v18/v19），框明显更贴合盘

### 待解决

- 只有 clip01、clip02 有人工圆心，其余 14 段是"拟合圆心 + 平均偏差 (34, 41)"推算的
- 因此 v18/v19 的对齐精度受限
- **改进方向：补齐剩余 14 段的机关中心标注**（每段 3~5 帧，工具已就绪）

---

## 9. 常用命令

```powershell
cd D:\yolo

# 单段视频推理（v11）
D:\envs\yolo\Scripts\python.exe scripts\predict.py --source "视频.mp4"

# 16 段批量
D:\envs\yolo\Scripts\python.exe scripts\batch_all.py --conf 0.3

# 生成数据集
D:\envs\yolo\Scripts\python.exe scripts\prepare_dataset.py --classes "blue,red" --frames "D:\datasets\energy_rune\frames2" --labels "D:\datasets\energy_rune\labels2" --out "D:\datasets\energy_rune\yolo3" --val-clips "04,12,16"

# 训练检测模型
D:\envs\yolo\Scripts\python.exe scripts\train.py --data "D:\datasets\energy_rune\yolo3\data.yaml" --name energy_v20 --epochs 180 --batch 16 --workers 2

# 训练双关键点 pose
D:\envs\yolo\Scripts\python.exe scripts\train.py --data "D:\datasets\energy_rune\yolo_pose2_aligned\data.yaml" --cfg "D:\yolo\scripts\yolo26n-pose-2kpt.yaml" --name energy_v20_pose --epochs 160 --batch 16 --workers 2

# 标注服务
D:\envs\yolo\Scripts\python.exe scripts\server.py --port 8711                    # 画框
D:\envs\yolo\Scripts\python.exe scripts\circle_label_server.py --port 8720      # 标圆心
```

---

## 10. 已知坑

| 坑 | 说明 |
|---|---|
| `--val-clips "04,12,16"` | **必须加引号**，否则 PowerShell 拆成数组 |
| `--classes` | 必须写 `"blue,red"` 两类，否则红方被当非法行丢弃 |
| 视频编码 | OpenCV 的 `mp4v` 浏览器**不能播**，必须用 ffmpeg 写 H.264 |
| 模型路径 | `config.py` 里改 `BLADE_MODEL`，不要在代码里硬编码 |
| 训练显存 | batch 16 @640 约 3 GB；multi_scale 会爆 8 GB |
| 中文路径 | 避免；PowerShell 传参容易乱码 |

---

## 11. `predict.py` 的框校正模式

```python
refine_boxes(img, boxes, mode=...)
```

| 模式 | 行为 |
|---|---|
| `none` | 不校正 |
| `centroid` | 对齐发光质心 |
| `circle` | Hough 圆拟合 |
| `ring` | 只做圆环吸附，失败则不动 |
| `auto` | 圆环吸附 + 常量平移兜底 |
| **`adaptive`** | **只在偏差大时才校正（当前默认）** |

常量平移参数（实测）：`dx = 0.209 × 框宽`，`dy = 0.263 × 框高`。

> 如果用 v18/v19（已对齐标注训练的），建议用 `--refine-mode none`，它们本身就准。

---

## 12. 建议的下一步

按性价比排序：

1. **补齐 14 个片段的机关中心标注**（每段 3~5 帧）
   工具：`circle_label_server.py`，端口 8720
   数据格式：每帧一行 `cx cy c`，扇叶中心若干行 `cx cy b`
2. 用补齐后的圆心重跑 `align_labels_to_circle.py` → 重建数据集 → 重训 v20
3. 若圆心精度达标（<3 px），可去掉所有后处理，直接用模型输出
4. 用 `rune_circle_per_clip.json` 的圆心/半径作为最终标定表固化

---

## 13. 文件清单（本包内）

```
handover/
├── HANDOVER.md              本文档
├── COMMANDS.md              命令清单
├── FINAL_REPORT.md          阶段总结
├── scripts/                 全部代码（.py .ps1 .yaml）
├── models/
│   ├── v11-best.pt          v11 检测模型（原始标注）
│   └── v19-best.pt          v19 pose 模型（对齐标注 + 2 关键点）
├── labels/
│   ├── labels2/             1896 个原始标注
│   ├── labels2_aligned/     对齐版标注（样本）
│   └── labels_center/       机关中心人工标注（118 帧）
├── config/
│   ├── rune_circle_per_clip.json   每段圆心半径标定表
│   ├── yolo3-data.yaml
│   └── pose2-data.yaml
├── runs/                    各版本 results.csv
└── samples/                 示例帧与效果图
```
