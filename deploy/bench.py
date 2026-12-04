# -*- coding: utf-8 -*-
"""
在目标机器上对比 PyTorch / TensorRT 的速度与角点一致性

用法:
    python deploy/bench.py --imgsz 1024 --glob "deploy/samples/*.jpg"
    python deploy/bench.py --imgsz 1280 --engine best_fp16.engine

只关心两件事:
  1) 每帧多久(前处理 + 推理 + 后处理分开看)
  2) 引擎给出的四个角点, 相对 FP32 偏了多少像素 —— 这个才决定 PnP 准不准
"""
import argparse
import glob
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np


def collect(model, images, imgsz, conf=0.01):
    """返回 [(图片序号, 置信度, 4x2 角点, 框)], 以及平均各项耗时"""
    out = []
    pre = inf = post = 0.0
    for index, image in enumerate(images):
        result = model.predict(source=image, imgsz=imgsz, conf=conf,
                               max_det=4, verbose=False)[0]
        pre += result.speed.get("preprocess", 0.0)
        inf += result.speed.get("inference", 0.0)
        post += result.speed.get("postprocess", 0.0)
        if result.boxes is None or len(result.boxes) == 0:
            continue
        for keypoints, score, box in zip(
            result.keypoints.xy.cpu().numpy(),
            result.boxes.conf.cpu().numpy(),
            result.boxes.xyxy.cpu().numpy(),
        ):
            if keypoints.shape == (4, 2):
                out.append((index, float(score),
                            keypoints.astype(np.float64), box.astype(np.float64)))
    n = max(len(images), 1)
    return out, pre / n, inf / n, post / n


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = ((a[2] - a[0]) * (a[3] - a[1])
             + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / union if union > 0 else 0.0


def corner_error(ref, other):
    """按 IoU 配对, 返回"一块板里最差那个角点"的偏差(像素)"""
    errors = []
    missed = 0
    for index, _, ref_keypoints, ref_box in ref:
        candidates = [(iou(ref_box, box), keypoints)
                      for (i, _, keypoints, box) in other if i == index]
        if not candidates:
            continue
        best_iou, best_keypoints = max(candidates, key=lambda item: item[0])
        if best_iou < 0.5:
            missed += 1
            continue
        errors.append(float(np.linalg.norm(ref_keypoints - best_keypoints, axis=1).max()))
    return errors, missed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--glob", default=str(ROOT / "deploy" / "samples" / "*.jpg"))
    parser.add_argument("--engine", default="best_fp16.engine")
    parser.add_argument("--limit", type=int, default=30)
    args = parser.parse_args()

    paths = sorted(glob.glob(args.glob))[: args.limit]
    if not paths:
        raise SystemExit("没有找到图片: %s\n先跑一次 main.py 存几张, 或指定 --glob" % args.glob)
    images = [cv2.imread(p) for p in paths]
    images = [im for im in images if im is not None]
    print("图片 %d 张, imgsz=%d" % (len(images), args.imgsz))

    from ultralytics import YOLO

    pt = YOLO(str(ROOT / "best.pt"), task="pose")
    ref, pre, inf, post = collect(pt, images, args.imgsz)
    print("FP32  前处理 %5.1f  推理 %5.1f  后处理 %4.1f  = %5.1f ms/帧"
          % (pre, inf, post, pre + inf + post))

    engine_path = ROOT / args.engine
    if not engine_path.is_file():
        raise SystemExit("引擎不存在: %s\n先跑 deploy/export_engine.py" % engine_path)
    model = YOLO(str(engine_path), task="pose")
    other, pre2, inf2, post2 = collect(model, images, args.imgsz)
    print("%-5s 前处理 %5.1f  推理 %5.1f  后处理 %4.1f  = %5.1f ms/帧"
          % (args.engine, pre2, inf2, post2, pre2 + inf2 + post2))

    speedup = (pre + inf + post) / max(pre2 + inf2 + post2, 1e-6)
    print("整体 %.2fx, 纯推理 %.2fx" % (speedup, inf / max(inf2, 1e-6)))

    errors, missed = corner_error(ref, other)
    if errors:
        errors = np.asarray(errors)
        print("角点误差(单板最差): 均值 %.2f px  中位 %.2f  p90 %.2f"
              % (errors.mean(), np.median(errors), np.percentile(errors, 90)))
        print("漏检 %d / %d" % (missed, len(ref)))
        # 换算成距离误差: 3 m 处数字宽约 73 px, 角点误差 e px -> 距离误差约 e/73
        print("换算距离误差(3 m): 中位 %.1f%%, p90 %.1f%%"
              % (np.median(errors) / 73 * 100, np.percentile(errors, 90) / 73 * 100))
    else:
        print("没有可配对的检测, 检查 images 里有没有装甲板")


if __name__ == "__main__":
    main()
