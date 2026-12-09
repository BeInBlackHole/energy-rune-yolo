"""
YOLO 训练入口（初始化 + 训练一体）
---------------------------------
检测（只标 rune 框 / 或 rune+hub）:
    python train.py --data D:\\datasets\\energy_rune\\yolo\\data.yaml --name energy_det

关键点（回归旋转中心，需 pose 标签 + kpt_shape）:
    python train.py --data D:\\datasets\\energy_rune\\yolo_pose\\data.yaml ^
        --cfg yolo26n-pose-1kpt.yaml --weights yolo26n-pose.pt --name energy_pose
"""
import argparse
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default=r"D:\yolo-weights\yolo26n.pt",
                    help="检测任务用 .pt；关键点任务改用 --cfg")
    ap.add_argument("--cfg", default="", help="自定义结构 yaml（如 1 关键点 pose）")
    ap.add_argument("--weights", default="", help="结构不同时，用它加载可迁移的预训练权重")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--name", default="energy_rune")
    ap.add_argument("--project", default=r"D:\yolo-runs")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--box", type=float, default=7.5, help="box 损失权重，越大越重视定位")
    ap.add_argument("--cls", type=float, default=0.5, help="分类损失权重")
    ap.add_argument("--mosaic", type=float, default=0.5, help="mosaic 增强概率")
    ap.add_argument("--multi-scale", action="store_true", help="多尺度训练")
    args = ap.parse_args()

    # ---- 初始化 ----
    if args.cfg:
        model = YOLO(args.cfg)                       # 从结构 yaml 建网络
        if args.weights:
            model = model.load(args.weights)         # 迁移形状匹配的权重
    else:
        model = YOLO(args.model)                     # 直接用官方预训练权重

    # ---- 训练 ----
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        amp=True,
        project=args.project,
        name=args.name,
        exist_ok=True,
        resume=args.resume,
        # 数据少、背景固定：适度增强即可，mosaic 开太猛会拼出不真实场景
        mosaic=args.mosaic,
        close_mosaic=15,
        multi_scale=args.multi_scale,
        box=args.box,
        cls=args.cls,
        degrees=5.0,          # 轻微旋转
        translate=0.1,
        scale=0.4,
        fliplr=0.0,           # 能量机关左右镜像不改变语义，但会干扰角度；先关
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,
        patience=50,
        cos_lr=True,
    )

    best = fr"{args.project}\{args.name}\weights\best.pt"
    print("\n训练完成，最佳权重:", best)


if __name__ == "__main__":
    main()
