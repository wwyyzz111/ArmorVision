# -*- coding: utf-8 -*-
# Python 3.13
from __future__ import annotations
import re
import sys
from pathlib import Path

import numpy as np


"""
armorDetector 类调用 YOLO 模型获取装甲板四角点

>> 传入: BGR 图像
   输出: 所有装甲板四角点的原始浮点坐标

1.只保留置信度最高的三个目标
*三个目标内无关于置信度的排序*

2.检查角点排序是否正确: 左上 → 右上 → 右下 → 左下
*角点在 order_corners() 内部完成 float32 的转换, 在传入 solvePnP 时将转换为 float64 双精度*

3.模型路径默认取本文件同目录下的 best.pt, 整个文件夹拷走就能跑
"""


#——————————————————————————————————————————————— 参数设置 ———————————————————————————————————————————————
# 模型默认放在本文件旁边, 不写死绝对路径: 换个电脑/换个目录都不用改代码
MODEL_PATH = Path(__file__).resolve().parent / "best.pt"

# 可选的独立 Ultralytics 源码目录; 本机没装 ultralytics 包时才需要, 不存在就跳过
ULTRALYTICS_SOURCE = r"D:\CvLearning\SourceCode\YOLOv8\ultralytics-8.3.163\src"

# 置信度阈值与推理尺寸
# 注意: 实际生效的值由 main.py 顶部"调参总入口 ② 检测"传进来,
# 这两行只是不传参时的兜底默认值, 调参请去 main.py 改, 不要只改这里
CONFIDENCE_THRESHOLD = 0.3
IMAGE_SIZE = 768
MAX_TARGETS = 3
#———————————————————————————————————————————————————————————————————————————————————————————————————————


class armorDetector:
    """调用 YOLO 位姿模型检测装甲板并返回四个角点"""

    def __init__(
        self,
        model_path=None,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
        image_size: int = IMAGE_SIZE,
        max_targets: int = MAX_TARGETS,
    ):
        # 独立源码目录存在时才加入模块搜索路径, 否则走正常 pip 安装的 ultralytics
        source_path = Path(ULTRALYTICS_SOURCE)
        if source_path.is_dir():
            resolved = str(source_path.resolve())
            if resolved not in sys.path:
                sys.path.insert(0, resolved)

        from ultralytics import YOLO

        weights = Path(model_path) if model_path is not None else MODEL_PATH
        # 只给文件名时相对本文件目录解析, 保证从任何工作目录启动都能找到
        if not weights.is_absolute():
            weights = Path(__file__).resolve().parent / weights
        if not weights.is_file():
            raise FileNotFoundError(
                f"找不到模型文件: {weights}\n"
                f"请把模型放到 {weights.parent} 目录下, 或用 model_path 参数指定"
            )

        # 必须显式指定 task: 否则加载 .engine/.onnx 时会被猜成 detect,
        # 输出按检测解码, 表现是"引擎跑得动但一个目标都检不出来"
        self.model = YOLO(str(weights), task="pose")
        # fuse 只对 PyTorch 权重有效; 引擎和 onnx 已经是优化过的图, 跳过
        if weights.suffix.lower() == ".pt":
            # 把 BatchNorm 折进卷积, 减少推理算子数量
            self.model.fuse()
        self.confidence_threshold = confidence_threshold
        self.image_size = image_size
        self.max_targets = max_targets

    def warmup(self):
        """用零图跑一次, 避免首帧初始化卡顿"""
        dummy_frame = np.zeros(
            (self.image_size, self.image_size, 3),
            dtype=np.uint8,
        )
        try:
            self.detect(dummy_frame)
        except AssertionError as exc:
            # TensorRT 引擎是定尺寸的: 编译时用 768, 运行时就必须给 768
            numbers = re.findall(r"\b(\d{3,4})\b", str(exc))
            engine_size = numbers[-1] if len(numbers) >= 2 else "?"
            raise RuntimeError(
                "模型输入尺寸和 DETECTION_IMAGE_SIZE 不一致。\n"
                "  DETECTION_IMAGE_SIZE = %d, 但引擎编译时用的是 %s。\n"
                "  改 main.py 顶部的 DETECTION_IMAGE_SIZE 为 %s, "
                "或用 deploy/export_engine.py --imgsz %d 重新编译。"
                % (self.image_size, engine_size, engine_size, self.image_size)
            ) from exc

    @staticmethod
    def order_corners(points: np.ndarray) -> np.ndarray:
        """按图像中的左上、右上、右下、左下顺序排列四点"""
        points = np.asarray(points, dtype=np.float32)
        center = np.mean(points, axis=0)
        angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
        ordered = points[np.argsort(angles)]

        # 图像坐标 y 轴向下, 正面积顺序对应沿四边形顺时针排列
        x = ordered[:, 0]
        y = ordered[:, 1]
        signed_area = np.sum(x * np.roll(y, -1) - y * np.roll(x, -1))
        if signed_area < 0:
            ordered = ordered[::-1]

        # 左上角通常是四点中 x + y 最小的点, 将它放到数组首位
        start_index = int(np.argmin(ordered[:, 0] + ordered[:, 1]))
        return np.roll(ordered, -start_index, axis=0)

    def detect_with_boxes(
        self,
        frame: np.ndarray,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """检测装甲板, 同时返回检测框和角点 [(框, 角点), ...]"""
        result = self.model.predict(
            source=frame,
            conf=self.confidence_threshold,
            imgsz=self.image_size,
            max_det=self.max_targets,
            verbose=False,
        )[0]

        if result.keypoints is None or result.boxes is None:
            return []

        keypoints = result.keypoints.xy.cpu().numpy()
        boxes = result.boxes.xyxy.cpu().numpy()

        detections: list[tuple[np.ndarray, np.ndarray]] = []
        for box, points in zip(boxes, keypoints):
            # 位姿模型必须为每个装甲板输出四个二维角点
            if points.ndim != 2 or points.shape[0] != 4 or points.shape[1] != 2:
                continue
            if not np.isfinite(points).all():
                continue

            detections.append(
                (box.astype(np.float64), self.order_corners(points))
            )

        return detections

    def detect(
        self,
        frame: np.ndarray,
    ) -> list[np.ndarray]:
        """检测装甲板, 返回置信度最高的三个目标的浮点角点"""
        return [corners for _, corners in self.detect_with_boxes(frame)]
