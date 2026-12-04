# -*- coding: utf-8 -*-
"""
在目标机器(如 Jetson Orin NX)上编译 TensorRT 引擎

用法(在 ArmorVision 目录下):
    python deploy/export_engine.py --imgsz 1024 --precision fp16
    python deploy/export_engine.py --imgsz 1024 --precision int8 --data deploy/calib.yaml

生成:
    best_fp16.engine / best_int8.engine

注意:
1) .engine 与 GPU 架构 + TensorRT 版本绑定, 换机器/升级 JetPack 都要重编。
2) imgsz 必须和 main.py 里的 DETECTION_IMAGE_SIZE 一致, 否则引擎会重建成动态形状,
   速度优势基本消失。
3) INT8 需要校准图。deploy/calib.yaml 里放几十张真实相机画面(见 README)。
"""
import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=str(ROOT / "best.pt"))
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--precision", default="fp16", choices=["fp32", "fp16", "int8"])
    parser.add_argument("--data", default=str(ROOT / "deploy" / "samples" / "calib.yaml"),
                        help="INT8 校准用的 yaml(需要 kpt_shape: [4, 2])")
    parser.add_argument("--workspace", type=int, default=4, help="GB")
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights, task="pose")
    kwargs = dict(format="engine", imgsz=args.imgsz, dynamic=False,
                  workspace=args.workspace)
    if args.precision == "fp16":
        kwargs["half"] = True
    elif args.precision == "int8":
        if not os.path.isfile(args.data):
            raise SystemExit("INT8 需要校准数据: %s 不存在" % args.data)
        kwargs["int8"] = True
        kwargs["data"] = args.data

    print("开始导出: imgsz=%d precision=%s" % (args.imgsz, args.precision))
    t0 = time.time()
    path = model.export(**kwargs)
    print("完成 %.1fs -> %s" % (time.time() - t0, path))
    print()
    print("下一步: 把 main.py 顶部 ② 检测 里的 DETECTION_MODEL 改成 %s"
          % Path(path).name)


if __name__ == "__main__":
    main()
