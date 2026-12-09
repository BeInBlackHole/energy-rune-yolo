# YOLO 能量机关工作区

在 VS Code 里打开 **`D:\yolo`** 这个文件夹（不是 `opencv-demo`）。

解释器和终端 PATH 已在这个工作区的 `.vscode/settings.json` 里配好，
**新开终端不用激活就能直接用 `python` / `yolo`**，两者都指向 `D:\envs\yolo`。

## 目录

```
D:\yolo\
├── datasets  ──┐
├── runs        ├─ 三个 junction（不占额外空间），指向真实数据
├── weights   ──┘
├── scripts\
│   ├── config.py              所有路径集中在这里
│   ├── server.py              标注服务（浏览器 http://127.0.0.1:8710）
│   ├── prepare_dataset.py     标注 -> 训练集
│   ├── train.py               训练入口
│   ├── predict.py             推理 + 打印中心点
│   └── yolo26n-pose-1kpt.yaml 单关键点模型结构
└── .vscode\                   任务、调试、解释器配置
```

| junction | 真实位置 |
|---|---|
| `datasets` | `D:\datasets\energy_rune` |
| `runs` | `D:\yolo-runs` |
| `weights` | `D:\yolo-weights` |

## 用任务跑（推荐）

`Ctrl+Shift+P` → `Tasks: Run Task`，里面已经配好：

| 任务 | 作用 |
|---|---|
| ① 启动标注服务 | 起 server.py，浏览器开 http://127.0.0.1:8710 |
| ② 生成数据集（blade） | 单类，标亮的扇叶 |
| ②b 生成数据集（rune+blade） | 两类，机关大框 + 扇叶小框 |
| ③ 训练（blade 检测） | 150 epoch |
| ③b 训练（单关键点 pose） | 回归旋转中心 |
| ④ 推理：当前打开的文件 | 对当前打开的图片/视频推理 |
| ④b 推理：整段原始视频 | 跑 clip 15 |
| ⑤ 检查环境 | 打印 python/torch/ultralytics 版本 |

## 命令行直接跑

```cmd
python scripts\predict.py --source datasets\frames\0186_c07_f0000.jpg
python scripts\predict.py --source datasets\raw\15_e88fdd8ef88df2c26a89d53c764281ff_f000000-000376.mp4 --conf 0.3
```

不用激活是因为工作区设置了 `terminal.integrated.env.windows`，PATH 里已经把
`D:\envs\yolo\Scripts` 排在最前。想绕过 VS Code 就用全路径：

```cmd
D:\envs\yolo\Scripts\python.exe scripts\predict.py --source <路径>
```

## 当前状态

| 项目 | 值 |
|---|---|
| 标注进度 | **531 / 539 帧**（还剩 8 帧），16 个片段全覆盖 |
| 标注语义 | `blade`（单类，发光扇叶盘） |
| 已训模型 | `runs\energy_blade_v3\weights\best.pt` |
| 数据集 | train 428 帧（13 片段）/ val 101 帧（片段 04、12、16） |
| 验证集 | P 0.982 / R 0.992 / mAP50 0.986 / mAP50-95 0.493 |
| **全量覆盖** | **539 帧里 531 帧检出（99%）**，750 个框 |
| 逐框评估 | P 0.970 / R 0.992 / F1 0.981，漏检帧 1/101 |
| 最弱片段 | clip 11（94%），其余 95%~100% |

### 版本对比

| 版本 | 训练帧数 | 片段数 | 全量覆盖 | 验证 mAP50 |
|---|---|---|---|---|
| v1 | 57 | 3 | 93% | 0.954 |
| v2 | 177 | 6 | 98% | 0.973 |
| **v3** | **529** | **16** | **99%** | **0.986** |

### 1280 分辨率实验（已否定）

原生 1280 重训更差，**不要用**：覆盖 90%、平均置信度 0.37~0.44（640 版是 0.62~0.81）。
31 张训练图在 1280 下过拟合。

## 推理

```cmd
python scripts\predict.py --source <图片或视频>
```

默认：模型 v3 + **不做框校正** + 视频输出 mp4 + 采样拼图。
结果在 `runs\<--name>\`，视频会自动用系统播放器打开。

### 框校正默认关闭的原因

实测三种方式相对标注框的表现：

| 方式 | IoU | 平均偏移 |
|---|---|---|
| **模型原始框** | **0.78** | **7 px** |
| 质心校正 | 0.41 | 30 px |
| Hough 圆拟合 | 0.42 | 28 px |

原始框本来就最贴合标注，校正反而把它推歪（尤其右侧扇叶，标注本就准确，
质心会把它们硬移 20~30 px）。需要时再手动开：

```cmd
python scripts\predict.py --source <视频> --refine --refine-mode centroid
```

### 全片段批量

```cmd
python scripts\batch_all.py --conf 0.3      # 16 段全部跑，约 105 秒
```

输出 `runs\all_clips\clip01..16\annotated.mp4` + `summary.md` + `overview.jpg`。

实测：4255 帧，4189 帧有检出（98%），5891 个目标，平均置信度 0.63~0.67。
低于 95% 的 clip 02/11/12 已逐帧核对，无检出帧都是**扇叶确实没点亮**。

## 环境

| 项目 | 值 |
|---|---|
| 解释器 | `D:\envs\yolo\Scripts\python.exe`（Python 3.12.10） |
| torch | 2.14.1+cu130 |
| ultralytics | 8.4.218 |
| GPU | RTX 5070 Laptop 8 GB（sm_120） |
