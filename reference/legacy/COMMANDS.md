# 命令清单（复制即可运行）

> 解释器统一用全路径 `D:\envs\yolo\Scripts\python.exe`，不需要激活 venv。
> 所有命令在 **`D:\yolo`** 目录下执行。

```powershell
cd D:\yolo
```

---

## 当前状态（2026-11-30）

| 项目 | 值 |
|---|---|
| 默认模型 | `energy_blade_v11`（yolo26n，双类） |
| 验证集 | P 0.998 / R 0.987 / mAP50 0.985 / **mAP50-95 0.707** |
| 标注进度 | **1896 / 2131 帧**，2741 个框（蓝 1455 / 红 1286） |
| 数据集 | train 1546 帧（13 片段）/ val 350 帧（片段 04、12、16） |
| 类别 | `0 = blue 蓝方`，`1 = red 红方` |
| 校正方式 | `centroid`（发光质心），grow 1.15 |
| 标注服务 | 8711（全量）、8712（仅 c13/c14） |

---

## 1. 单段视频 / 单张图片推理

```powershell
D:\envs\yolo\Scripts\python.exe scripts\predict.py --source "C:\路径\视频.mp4"
```

常用参数：

| 参数 | 说明 |
|---|---|
| `--conf 0.3` | 置信度阈值（默认 0.25） |
| `--refine-mode centroid` | 发光质心校正（默认） |
| `--refine-mode ring` | 圆环吸附（命中时最准，约 90% 命中） |
| `--refine-mode circle` | Hough 圆拟合（旧方案，不推荐） |
| `--no-refine` | 不校正，用模型原始框 |
| `--sheet 16` | 拼图采样帧数 |
| `--video` / `--no-video` | 是否输出 mp4（默认出） |
| `--name 我的测试` | 输出目录名（`runs\我的测试\`） |
| `--no-open` | 不自动播放/打开 |

例：

```powershell
D:\envs\yolo\Scripts\python.exe scripts\predict.py --source "C:\Users\Beinblackhole\AppData\Local\Temp\12_cd80affdc66820687ba39969ce596740_f000801-001143 (1).mp4" --conf 0.3 --name clip12_test
```

输出：`D:\yolo-runs\clip12_test\annotated.mp4` + `sheet.jpg`

---

## 2. 16 段原始视频批量跑

```powershell
D:\envs\yolo\Scripts\python.exe scripts\batch_all.py --conf 0.3
```

- 约 110 秒，输出 `D:\yolo-runs\all_clips\clip01..16\annotated.mp4`
- 同时生成 `summary.md`（统计表）和 `overview.jpg`（16 格总览）

---

## 3. 生成训练集

```powershell
D:\envs\yolo\Scripts\python.exe scripts\prepare_dataset.py --classes "blue,red" --frames "D:\datasets\energy_rune\frames2" --labels "D:\datasets\energy_rune\labels2" --out "D:\datasets\energy_rune\yolo2" --val-clips "04,12,16"
```

> `--val-clips "04,12,16"` **必须加引号**，否则 PowerShell 当数组拆开，验证集就空了。
> `--classes` 必须写两类，否则红方（类别 1）的框会被当非法行丢弃。

---

## 4. 训练

```powershell
D:\envs\yolo\Scripts\python.exe scripts\train.py --data "D:\datasets\energy_rune\yolo2\data.yaml" --name energy_blade_v12 --epochs 180 --batch 16 --workers 2
```

- 1546 帧约 35~45 分钟（实际会早停，通常 60~80 轮就停）
- 输出 `D:\yolo-runs\energy_blade_v12\weights\best.pt`
- 换默认模型：改 `scripts\config.py` 第 28 行

```python
BLADE_MODEL = RUNS / "energy_blade_v12" / "weights" / "best.pt"
```

### 已验证无效的方向（别再试）

| 尝试 | 结果 |
|---|---|
| 输入分辨率 960 / 1280 | 无提升，推理慢一倍 |
| 换 yolo26s（4 倍参数） | 无提升，慢 78% |
| 推理前做 CLAHE / tophat 等预处理 | 无提升，tophat 掉 24% 检出 |
| 放大/平移框做后处理校正 | 与标注冲突，越修越偏 |

### 模型演进

| 版本 | 标注帧 | 类别 | mAP50-95 |
|---|---|---|---|
| v6 | 1508 | 单类 | 0.530 |
| v8 | 1631 | 双类 | 0.637 |
| v10 | 1733 | 双类 | 0.701 |
| **v11** | **1896** | **双类** | **0.707** |

---

## 5. 标注服务

```powershell
# 全量（2131 张）
D:\envs\yolo\Scripts\python.exe scripts\server.py --frames "D:\datasets\energy_rune\frames2" --labels "D:\datasets\energy_rune\labels2" --port 8711

# 只看某几个片段（例：13、14）
D:\envs\yolo\Scripts\python.exe scripts\server.py --frames "D:\datasets\energy_rune\frames2" --labels "D:\datasets\energy_rune\labels2" --port 8712 --only-clips "13,14"
```

关掉终端也继续跑：

```powershell
Start-Process -FilePath "D:\envs\yolo\Scripts\python.exe" -ArgumentList "D:\yolo\scripts\server.py","--frames","D:\datasets\energy_rune\frames2","--labels","D:\datasets\energy_rune\labels2","--port","8711" -WindowStyle Hidden -WorkingDirectory "D:\yolo"
```

### 标注快捷键

| 键 | 作用 |
|---|---|
| 拖拽 | 画框 |
| `Delete` | 删除选中框 |
| `W` | 清空本帧所有框 |
| `1` / `2` | 切蓝方 / 红方（打开帧时按片段自动切） |
| `A` / `D` | 上一张 / 下一张（自动保存） |
| `F` | 跳到下一个未标帧 |
| `C` | 继承上一帧的框 |
| `S` | 手动保存 |

> 没有自动吸附，画在哪就是哪。

---

## 6. 评估

```powershell
# 逐片段检出覆盖率（539 张抽帧）
D:\envs\yolo\Scripts\python.exe scripts\eval_coverage.py

# 指定模型
D:\envs\yolo\Scripts\python.exe scripts\eval_coverage.py --model D:\yolo-runs\energy_blade_v11\weights\best.pt

# 验证集 P/R/F1（IoU 0.5 一对一匹配）
D:\envs\yolo\Scripts\python.exe scripts\eval_pr.py --clips "04,12,16" --conf 0.25

# 漏检分析 + 无检出帧截图
D:\envs\yolo\Scripts\python.exe scripts\check_missed.py --video "C:\路径\视频.mp4"
```

---

## 7. 其他工具

| 脚本 | 作用 |
|---|---|
| `audit_io.py` | 检查图片/标签/数据集/视频一致性 |
| `check_label_consistency.py` | 框尺寸分布 |
| `extract_dense.py --step 2` | 从原始视频加密抽帧 |
| `make_overview.py` | 重生成 16 格总览图 |
| `mode_compare.py` | 三种校正模式同帧对比 |
| `recolor_labels.py` | 按片段把单类标注改成蓝/红两类 |

---

## 8. 目录结构

```
D:\yolo\
├── scripts\            所有脚本
├── datasets\  →  D:\datasets\energy_rune     （junction）
├── runs\      →  D:\yolo-runs                （junction）
├── weights\   →  D:\yolo-weights             （junction）
├── COMMANDS.md         本文件
└── README.md           项目说明

D:\datasets\energy_rune\
├── raw\        16 段原始视频
├── frames2\    2131 张图（每 2 帧取 1）
├── labels2\    1896 个标注
└── yolo2\      训练集（train 1546 / val 350）

D:\yolo-runs\
├── energy_blade_v11\     ← 当前默认
├── energy_blade_v10_2cls\
├── energy_blade_v8_2cls\
├── ...（共 10 个版本）
└── all_clips\            16 段批量结果

D:\backup\               标注与模型备份
```
