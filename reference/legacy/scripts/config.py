"""
统一路径配置。所有脚本都从这里取路径，换机器只改这一个文件。
"""
from pathlib import Path

WORKSPACE = Path(r"D:\yolo")

# ---- 数据 ----
DATA_ROOT = Path(r"D:\datasets\energy_rune")
RAW = DATA_ROOT / "raw"          # 16 段原始 mp4
FRAMES = DATA_ROOT / "frames"    # 抽好的 jpg（539 张）
LABELS = DATA_ROOT / "labels"    # 标注 txt（YOLO 格式）
YOLO_OUT = DATA_ROOT / "yolo"    # prepare_dataset.py 生成的训练集

# ---- 模型与产物 ----
WEIGHTS = Path(r"D:\yolo-weights")   # 预训练权重
RUNS = Path(r"D:\yolo-runs")         # 训练/推理输出

# ---- 常用权重 ----
PRETRAINED = WEIGHTS / "yolo26n.pt"
PRETRAINED_POSE = WEIGHTS / "yolo26n-pose.pt"
POSE_1KPT_CFG = WORKSPACE / "scripts" / "yolo26n-pose-1kpt.yaml"

# ---- 已有训练结果 ----
# v3 用 529 帧、16 片段全覆盖训练，全量覆盖 99%，默认用它
BLADE_MODEL = RUNS / "energy_blade_v11" / "weights" / "best.pt"
BLADE_MODEL_V10 = RUNS / "energy_blade_v10_2cls" / "weights" / "best.pt"
BLADE_MODEL_V8 = RUNS / "energy_blade_v8_2cls" / "weights" / "best.pt"
BLADE_MODEL_V6 = RUNS / "energy_blade_v6" / "weights" / "best.pt"
BLADE_MODEL_V5 = RUNS / "energy_blade_v5" / "weights" / "best.pt"
BLADE_MODEL_V4 = RUNS / "energy_blade_v4" / "weights" / "best.pt"
BLADE_MODEL_V3 = RUNS / "energy_blade_v3" / "weights" / "best.pt"
BLADE_MODEL_V2 = RUNS / "energy_blade_v2" / "weights" / "best.pt"
BLADE_MODEL_V1 = RUNS / "energy_blade" / "weights" / "best.pt"

# ---- 标注服务 ----
PORT = 8710
