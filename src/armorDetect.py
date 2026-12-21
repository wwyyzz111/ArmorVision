# -*- coding: utf-8 -*-
# Python 3.13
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
"""


#——————————————————————————————————————————————— 参数设置 ———————————————————————————————————————————————
# 模型与YOLO源码库路径
MODEL_PATH = r"D:\CvLearning\RobotMaster\Number_pose_model\runs\yolo11n-pose  imgsz=768\weights\best.pt"
ULTRALYTICS_SOURCE = r"D:\CvLearning\SourceCode\YOLOv8\ultralytics-8.3.163\src"

# 置信度阈值与推理尺寸
CONFIDENCE_THRESHOLD = 0.3
IMAGE_SIZE = 768
#———————————————————————————————————————————————————————————————————————————————————————————————————————


class armorDetector:
    """调用 YOLO 位姿模型检测装甲板并返回四个角点"""

    def __init__(
        self,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
        image_size: int = IMAGE_SIZE,
    ):
        # 将独立的 Ultralytics 源码目录加入模块搜索路径
        source_path = str(Path(ULTRALYTICS_SOURCE).resolve())
        if source_path not in sys.path:
            sys.path.insert(0, source_path)

        from ultralytics import YOLO

        self.model = YOLO(str(Path(MODEL_PATH)))
        # 把 BatchNorm 折进卷积, 减少推理算子数量
        self.model.fuse()
        self.confidence_threshold = confidence_threshold
        self.image_size = image_size

    def warmup(self):
        """用零图跑一次, 避免首帧初始化卡顿"""
        dummy_frame = np.zeros(
            (self.image_size, self.image_size, 3),
            dtype=np.uint8,
        )
        self.detect(dummy_frame)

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
            max_det=3,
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