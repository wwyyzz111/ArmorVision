# -*- coding: utf-8 -*-
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np


"""
PnPSolver 类解算装甲板位姿并将结果返回至 PnPResult 类

>> 传入: 所有装甲板四角点的原始浮点坐标, 当前时刻的 R_imu2vehicle, 时间戳
   输出: list[时间戳, 四角平均重投影误差, T_armor2vehicle, yaw_armor2vehicle]

1.坐标链: camera -> imu -> vehicle
R_armor2vehicle = R_imu2vehicle @ R_CAMERA2IMU @ R_armor2camera
T_armor2vehicle = R_imu2vehicle @ (R_CAMERA2IMU @ T_armor2camera + T_CAMERA2IMU) + T_IMU2VEHICLE

2.平面四点的 PnP 存在镜像双解, 用 solvePnPGeneric 取全部解后, 保留外法线朝向相机的那个解
"""


#———————————————————————————————— 参数设置 ————————————————————————————————
# 装甲板实际角点坐标(顺序为: 左上 → 右上 → 右下 → 左下)
OBJECT_POINTS = np.zeros((4, 3), dtype=np.float64)

# 相机内参矩阵
CAMERA_MATRIX = np.zeros((3, 3), dtype=np.float64)
# 相机畸变系数
DISTORTION_COEFFS = np.zeros(5, dtype=np.float64)

# 四个角点的平均重投影误差上限(单位: 像素)
MEAN_REPROJECTION_ERROR_LIMIT_PX = 0.0
# 单个角点的最大重投影误差上限(单位: 像素)
MAX_SINGLE_CORNER_ERROR_LIMIT_PX = 0.0

# 相机坐标系 → IMU 坐标系 的旋转矩阵与平移向量
R_CAMERA2IMU = np.zeros((3, 3), dtype=np.float64)
T_CAMERA2IMU = np.zeros(3, dtype=np.float64)

# IMU 坐标系 → 整车坐标系 的平移向量
T_IMU2VEHICLE = np.zeros(3, dtype=np.float64)
#—————————————————————————————————————————————————————————————————————————


def _reprojection_error(
    image_points: np.ndarray,
    rvec_armor2camera: np.ndarray,
    t_armor2camera: np.ndarray,
) -> tuple[float, float]:
    """返回四个角点的平均重投影误差和最大单点重投影误差"""
    projected_points, _ = cv2.projectPoints(
        OBJECT_POINTS,
        rvec_armor2camera,
        t_armor2camera,
        CAMERA_MATRIX,
        DISTORTION_COEFFS,
    )
    projected_points = projected_points.reshape(-1, 2)

    # 逐个计算投影点和原始角点之间的欧氏距离
    distances = np.linalg.norm(
        projected_points - image_points,
        axis=1,
    )

    mean_error = float(np.mean(distances))
    max_error = float(np.max(distances))
    return mean_error, max_error


def _solve_armor(image_points: np.ndarray):
    """解算单块装甲板在相机坐标系下的位姿"""
    solution_count, rvecs, tvecs, _ = cv2.solvePnPGeneric(
        OBJECT_POINTS,
        image_points,
        CAMERA_MATRIX,
        DISTORTION_COEFFS,
        flags=cv2.SOLVEPNP_IPPE,
    )

    best_solution = None
    best_mean_error = float("inf")

    for index in range(solution_count):
        rvec = rvecs[index]
        t_armor2camera = tvecs[index].reshape(3)

        # 装甲板必须在相机前方
        if t_armor2camera[2] <= 0.0:
            continue

        R_armor2camera, _ = cv2.Rodrigues(rvec)

        # 外法线朝向相机(与相机到装甲板的视线方向夹角大于 90°)
        if R_armor2camera[:, 0] @ t_armor2camera >= 0.0:
            continue

        mean_error, max_error = _reprojection_error(
            image_points,
            rvec,
            t_armor2camera,
        )

        if (
            mean_error > MEAN_REPROJECTION_ERROR_LIMIT_PX
            or max_error > MAX_SINGLE_CORNER_ERROR_LIMIT_PX
        ):
            continue

        if mean_error < best_mean_error:
            best_mean_error = mean_error
            best_solution = (t_armor2camera, R_armor2camera, mean_error)

    return best_solution


@dataclass
class PnPResult:
    """PnP 解算结果"""
    # 该帧的采集时间戳(秒, 与相机线程使用同一时钟)
    timestamp: float

    # 四个角点的平均重投影误差(单位: 像素)
    reprojection_error_px: float

    # 装甲板原点在整车坐标系中的位置(单位: 米)
    T_armor2vehicle: np.ndarray

    # 装甲板外法线在整车坐标系水平面内的方位角(单位: 弧度)
    # 装甲板正对己方时为 0
    yaw_armor2vehicle: float


class PnPSolver:

    @staticmethod
    def solve(
        all_armor_corners: Sequence[np.ndarray],
        R_imu2vehicle: np.ndarray,
        timestamp: float,
    ) -> list[PnPResult]:
        """批量解算所有装甲板, 返回解算成功的结果列表"""
        # camera -> vehicle 的合并变换, 一帧内只计算一次
        R_camera2vehicle = R_imu2vehicle @ R_CAMERA2IMU
        T_camera2vehicle = R_imu2vehicle @ T_CAMERA2IMU + T_IMU2VEHICLE

        successful_results: list[PnPResult] = []

        for corners in all_armor_corners:
            solution = _solve_armor(np.asarray(corners, dtype=np.float64))
            if solution is None:
                continue

            t_armor2camera, R_armor2camera, mean_error = solution

            # 将装甲板位姿从相机坐标系转换到整车坐标系
            T_armor2vehicle = (
                R_camera2vehicle @ t_armor2camera + T_camera2vehicle
            ).reshape(3)
            R_armor2vehicle = R_camera2vehicle @ R_armor2camera

            # 装甲板坐标系的 x 轴是外法线方向, 取反后
            # 装甲板正对己方时 yaw 为 0
            yaw_armor2vehicle = math.atan2(
                -R_armor2vehicle[1, 0],
                -R_armor2vehicle[0, 0],
            )

            successful_results.append(
                PnPResult(
                    timestamp=float(timestamp),
                    reprojection_error_px=mean_error,
                    T_armor2vehicle=T_armor2vehicle,
                    yaw_armor2vehicle=yaw_armor2vehicle,
                )
            )

        return successful_results