# 能量机关 YOLO 教学工程

**实训入口。** 打开本目录的 `YOLO-VSCode-实训手册.docx`。课件中任务 01–04 用于准备和读懂项目，任务 10–13 用于独立修改参数、训练、生成自己的视频和对照实验。任务 09 保存每次评估到按实验名区分的目录。

## 在 Linux 上一键安装（新增）

本仓库同时支持在干净的 Linux 上安装运行。**数据不随仓库分发**，因此装好之后：

- ✅ 可以：启动浏览器训练台、用随仓库提供的三版权重做推理、跑视频对照
- ❌ 不可以：重建数据集、重新训练（这些需要原始帧、原始视频和标注 zip）

### 安装

```bash
# 方式一：远程一行安装
curl -fsSL https://raw.githubusercontent.com/BeInBlackHole/energy-rune-yolo/main/install.sh | bash

# 方式二：克隆后本地安装
git clone https://github.com/BeInBlackHole/energy-rune-yolo.git
cd energy-rune-yolo
bash install.sh
```

安装脚本会创建 `.venv`、装依赖、把 `energy-rune` 和 `energy-rune-check` 放到 `~/.local/bin`。首次会下载 PyTorch（约 1–2 GB）。

```bash
energy-rune                 # 启动训练台，默认 http://127.0.0.1:8765/
energy-rune --port 9000     # 换端口
energy-rune-check           # 检查依赖、GPU 和数据是否齐全
bash install.sh --uninstall # 卸载
```

不装到系统里也可以直接用 `./run.sh` 启动。

仓库带了一个 CI 工作流，每次推送会在干净的 `ubuntu-24.04` 上把
「本地模式安装 → 起服务 → 访问首页 → 环境自检 → 卸载 → 远程模式安装」整条链路走一遍，这也是判断安装脚本是否可用的可靠依据。

> 工作流目前放在 `ci/linux-install.yml`，因为推送它的 PAT 需要额外的 `workflow` 权限。
> 想启用 CI，把它移动到 `.github/workflows/` 即可：
> `mkdir -p .github/workflows && git mv ci/linux-install.yml .github/workflows/ && git commit -m ci && git push`

### 试用推理（不需要数据集）

仓库带了样例视频 `samples/clip16.mp4`（102 帧，720p/30fps），装完直接跑：

```bash
energy-rune-infer          # 不传参数 = 跑样例视频
```

输出：

```
runtime/infer/clip16/clip16_annotated.mp4   标注后的视频
runtime/infer/clip16/detections.csv         逐帧检测统计
```

换成自己的素材：

```bash
energy-rune-infer --source /path/to/your.mp4                      # 视频
energy-rune-infer --source /path/to/frame.jpg                     # 单张图片
energy-rune-infer --source /path/to/folder/ --conf 0.4            # 目录批量
energy-rune-infer --source your.mp4 --weights models/v19_original_best.pt
```

也可以直接用 Python 调：

```bash
python src/infer.py --source samples/clip16.mp4 --name demo
```

> 在 Windows 开发机上，把 `energy-rune-infer` 换成
> `D:/envs/yolo/Scripts/python.exe src/infer.py` 即可。

### 准备数据（可选）

装完之后如果 `energy-rune-check` 提示输入缺失，按下面的结构放好，然后用一个环境变量指过去：

```bash
export ENERGY_RUNE_HOME=/data/energy_rune
```

```
$ENERGY_RUNE_HOME/
├── frames2/                  # 2,131 张原始帧（*.jpg）
├── raw/                      # 16 段原始视频（01_*.mp4 ... 16_*.mp4）
├── labels_original.zip       # 原始标注包
├── yolo_pose2_aligned/       # 双关键点数据集（含 data.yaml）
└── weights/yolo26n.pt        # 通用预训练权重
```

### 配置项与优先级

所有路径按 **环境变量 → `project.json` → 平台默认值** 逐级解析：

| 环境变量 | 对应 `project.json` | 默认值（Linux） |
|---|---|---|
| `ENERGY_RUNE_HOME` | — | `~/.local/share/energy-rune` |
| `ENERGY_RUNE_FRAMES` | `frames` | `$HOME/frames2` |
| `ENERGY_RUNE_RAW_VIDEOS` | `raw_videos` | `$HOME/raw` |
| `ENERGY_RUNE_LABELS_ZIP` | `labels_zip` | `$HOME/labels_original.zip` |
| `ENERGY_RUNE_LEGACY_POSE_DATASET` | `legacy_pose_dataset` | `$HOME/yolo_pose2_aligned` |
| `ENERGY_RUNE_AMP_CHECK_WEIGHTS` | `amp_check_weights` | `$HOME/weights/yolo26n.pt` |
| `ENERGY_RUNE_DATASETS_ROOT` | `datasets_root` | `$ENERGY_RUNE_HOME` |
| `ENERGY_RUNE_RUNS_ROOT` | `runs_root` | `$HOME/yolo-runs` |
| `ENERGY_RUNE_DEVICE` | — | 自动：有 CUDA 用 `0`，否则 `cpu` |

> `project.json` 里保留的是 Windows 开发机的 `D:/` 盘路径。在 Linux 上这些盘符路径会被**自动忽略**并回退到上表默认值，所以 clone 下来即可运行，不必先改配置文件。要用别的目录就设环境变量。

### GPU 说明

默认安装的是 CPU 版 PyTorch，推理和前端都能用，但训练会非常慢。需要 CUDA 时先按 [pytorch.org](https://pytorch.org) 装对应版本，再执行 `pip install -r requirements.txt`：

```bash
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

`src/train.py` 会自动检测设备，CPU 上不会强行开启 AMP。

### 与 Windows 流程的差异

- `.vscode/tasks.json` 现在使用**当前选中的 Python 解释器**（`${command:python.interpreterPath}`），
  Linux 上只要用 `Python: Select Interpreter` 选中 `./.venv/bin/python` 即可直接跑任务；
  需要 Python 扩展已安装
- `*.cmd` 启动脚本仅限 Windows
- `reference/legacy/` 是历史存档，内部仍保留当时的 Windows 绝对路径，未做修改，仅作阅读参考

## 参数实训

1. 完成任务 04 后，打开 `experiments/lesson.json`。第一次保持 `epochs=1`、`batch=8`，实验名 `first_debug`。
2. 运行 **10 预检参数（不开始训练）**，选择 `lesson.json`，确认终端里的输入权重、数据集、轮数、批大小和输出路径。
3. 运行 **11 用参数配置开始训练**，选同一文件。检查 `runtime/runs/first_debug/args.yaml`、`results.csv` 和 `weights/best.pt`。
4. 运行 **09 验证自己训练的权重**，输入 `first_debug`。结果在 `runtime/evaluation/first_debug/`。
5. 运行 **12 生成自己模型的视频**，使用同一个实验名、片段 `12`、阈值 `0.25`。结果在 `runtime/videos/` 下你输入的视频目录。
6. 独立对照实验使用 `batch16.json`、`batch8.json`，逐个预检和训练。两份均完成后运行 **13 对照两次训练的耗时和指标**，基准填 `learn_batch16`，候选填 `learn_batch8`。

只改一个训练参数时，另换实验名保存。若想从命令行运行自己的配置，在工作区打开终端，运行 `D:/envs/yolo/Scripts/python.exe src/train.py --config experiments/lesson.json --plan`。同名的命令行选项会覆盖 JSON 对应值。把图像尺寸保持为 32 的倍数，首次实训先用 640；旧的 960/1280 试验并未解决偏框。

这个工作区把原始图片和标注、发光盘校正、双关键点训练、验证和视频对照串成可执行的实验。`src` 是本次整理过的主流程。`reference/legacy` 保留之前的 63 个实验脚本和记录，适合对照阅读。

## 第一次打开

1. 在 VS Code 打开 `Energy-Rune.code-workspace`，也可以双击 `Open-VSCode.cmd`。
2. 在右下角确认 Python 是 `D:\envs\yolo\Scripts\python.exe`。如果显示系统 Python，按 `Ctrl+Shift+P`，运行 `Python: Select Interpreter`，选择这个完整路径。
3. 按 `Ctrl+Shift+P` → `Tasks: Run Task` → **01 检查 Python、GPU 和数据**。期望看到 `CUDA available: True`、2,131 张原帧和 16 段视频。
4. 跑 **02 查看一帧的标注校正**，打开 `runtime/label_01585_c12_f0152.jpg`。橙框是原标注，绿框是根据发光环移动后的框。也可先看[随工程附带的示例图](data/results/label_demo.jpg)，再跟着[逐步教程](docs/项目与源码教程.md)阅读对应函数。

任务直接调用已配置的 Python，正常使用时可以跳过手动激活虚拟环境。Python、Python Debugger 和 Pylance 扩展用于编辑和断点调试。工作区使用本机现有的 `D:` 盘数据和环境；若目录迁移，同步修改 `project.json` 和 `.vscode` 中的解释器路径。 [VS Code Python 环境](https://code.visualstudio.com/docs/python/environments) · [VS Code 任务](https://code.visualstudio.com/docs/debugtest/tasks)

## VS Code 任务怎么选

| 想做什么 | 任务 | 产物 |
|---|---|---|
| 确认环境与输入 | 01 检查 Python、GPU 和数据 | 终端的版本、GPU、路径和数据数量 |
| 看原始框如何校正 | 02 查看一帧的标注校正 | `runtime/label_01585_c12_f0152.jpg` |
| 直接看新版推理 | 03 生成片段 12 的对照视频 | `runtime/videos/clip12_review/compare.mp4` |
| 从原始包重建数据 | 04 重建校正训练集 | `runtime/dataset/`，1,543 张训练图、343 张验证图 |
| 复现本项目的微调 | 05 复现 10 轮训练 | `runtime/runs/<实验名>/weights/best.pt` 和 `results.csv` |
| 比较随工程附带的三个权重 | 06 验证内置三版权重 | `runtime/evaluation/` 下的指标和逐样本 CSV |
| 查看全数据源实际效果 | 07 生成全部 16 段合集 | `runtime/videos/all_16/compare.mp4` 和章节索引 |
| 学习浏览器训练台 | 08 打开浏览器训练台 | `http://127.0.0.1:8765/` 和 `runtime/frontend/` |
| 评估自己刚跑的模型 | 09 验证自己训练的权重 | 指标 CSV，候选权重来自所填实验名 |

任务 **01、02、03、07、08** 可以直接运行。任务 **05、06、09** 先准备 `runtime/dataset`，没有时跑 **04**。如果已经有数据，04 会给出已有目录提示。需要重建时先把该目录归档，再次运行。训练窗口和浏览器训练台可以分别使用，同一时间建议只启动一个 GPU 训练任务。

## 源码、课程和历史记录

- [项目与源码教程](docs/项目与源码教程.md)包括模型结构、标注、环模板、训练、评估、视频和前端。
- [遇到的问题与排查手册](docs/遇到的问题与排查.md)按工程、标注、训练、后处理、圆拟合、关键点列出问题和处理经验。
- `models/` 内有原 v19、上一轮微调 v19 和发光盘校正版 v19。
- `data/results/` 是已经完成的 10 轮训练和对照结果。`runtime/` 是你在这个工作区新运行的产物。
- `reference/legacy/` 有 v11、初版 v19、标注工具、旧圆拟合脚本和项目交接说明。旧脚本保留了当时的绝对路径和重建行为，日常运行使用 `src/` 的入口。

## 调试入口

打开 `src/inspect_label.py`，在 `result = locate_disk(gray, origin)` 左侧按 **F9**。按 **F5**，选择 **讲解：单帧标注校正**。停下后看 `origin` 与 `half`，按 **F10** 执行这一行，观察 `result['xy']`、`peak` 和 `support`。具体练习和断点位置见教程。 [VS Code Python 调试](https://code.visualstudio.com/docs/python/debugging)

## 交付前验证记录

在本机解释器与 RTX 5070 Laptop GPU 上，已从原始 ZIP 重建 1,543 张训练图和 343 张验证图，跑通一轮 GPU 训练并确认生成 `best.pt`，复测随工程附带的三版权重，并解码核对片段 12 对照视频的 343 帧。打包保留已完成的 10 轮权重和实验数据表；新的训练和视频会在使用时写入 `runtime/`。
