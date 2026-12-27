# -*- coding: utf-8 -*-
import math
import queue
import threading

import cv2
import numpy as np

from HikCamera import HikCamera
from armorDetect import armorDetector


"""
单相机脚本: 海康相机 -> YOLO -> 数字外接矩形 -> PnP -> EKF -> 画面

>> 传入: 无
   输出: 检测框, 数字四边形, PnP 解算结果, EKF 推出的四块装甲板, 数值

1.目标装甲板没有灯条, 唯一的标识是板上的数字, 所以识别找回的是"数字的最小外接矩形"
   矩形由 cv2.minAreaRect 给出, 不用 approxPolyDP 去逼近:
   数字的轮廓不是四边形, 硬逼四个点只会得到一个歪掉的多边形

2.只用 YOLO 的检测框定位 ROI, 框以外的画面完全不看; ROI 里做四种二值化,
   全部算成外接矩形后挑一个: 代价 = 中心偏移 + 权重 * |ln(面积比)|

3.数字贴在装甲板正面, 所以数字的位姿就是板子的位姿, PnP 直接解它
   相机是 x 向右 y 向下 z 向前, 而 EKF 需要第三个分量是竖直方向,
   进滤波前只是把分量换个顺序: x = 前 = 相机 z, y = 右 = 相机 x, z = 下 = 相机 y

4.装甲板坐标系: x 为外法线(指向相机), y 为横向, z 为纵向
   装甲板正对自己时角度是 ±180°(外法线朝后)

按键:
   1/2/3/4  强制只用一个二值化方法      0  回到自动选最优
   r        打开/关闭角点细化             d  显示二值化中间结果
   k        打开/关闭滤波(单独看识别)
   q / ESC  退出
"""


#—————————————————————————————— 数字尺寸 ————————————————————————————————
# 板上那个数字的最小外接矩形的实际宽高(单位: 米), 拿尺子量了填这里
# PnP 全靠它把像素换算成米: 填小了距离会整体偏近, 填大了整体偏远, 是等比例的
DIGIT_WIDTH_M = 0.057   # 2026-12-27 实测白色数字面板宽 57 mm
DIGIT_HEIGHT_M = 0.090  # 2026-12-27 实测白色数字面板高 90 mm

# 数字四角(单位: 米), 顺序必须是 order_corners 输出的 左上 -> 右上 -> 右下 -> 左下
# 装甲板坐标系: x 是外法线, y 指向画面左侧, z 指向画面下方
# 这个顺序错了(哪怕只是整体错开 180°)会让枚举出来的解全部落在相机后面,
# 表现就是"检测到了但 PnP 一个解都没有"
OBJECT_POINTS = np.array(
    [
        [0.0, +DIGIT_WIDTH_M * 0.5, -DIGIT_HEIGHT_M * 0.5],
        [0.0, -DIGIT_WIDTH_M * 0.5, -DIGIT_HEIGHT_M * 0.5],
        [0.0, -DIGIT_WIDTH_M * 0.5, +DIGIT_HEIGHT_M * 0.5],
        [0.0, +DIGIT_WIDTH_M * 0.5, +DIGIT_HEIGHT_M * 0.5],
    ],
    dtype=np.float64,
)

#———————————————————————————————— 相机参数 ————————————————————————————————
# 相机内参矩阵: fx, fy 为焦距(像素), cx, cy 为主点
CAMERA_MATRIX = np.array(
    [
        [3135.963909, 0.0, 810.475384],
        [0.0, 3137.595933, 563.157472],
        [0.0, 0.0, 1.0]
    ],
    dtype=np.float64,
)
# 相机畸变系数
DISTORTION_COEFFS = np.array(
    [
        -0.363716,   # k1
        -0.379271,    # k2
        0.000605, # p1
        -0.003706, # p2
        0.0,     # k3
    ],
    dtype=np.float64,
)

# 内参的逆, DLT 求解平移时要用
INVERSE_CAMERA_MATRIX = np.linalg.inv(CAMERA_MATRIX)

#———————————————————————————————— 解算参数 ————————————————————————————————
# 暴力选举的搜索范围: 正对相机两侧各搜多少度, 以及步长
YAW_RANGE_DEG = 90.0
YAW_STEP_DEG = 1.0

# 重投影误差上限(像素), 拟合太差的解直接丢弃
MEAN_REPROJECTION_ERROR_LIMIT_PX = 2.0
MAX_SINGLE_CORNER_ERROR_LIMIT_PX = 5.0

# 四边形在图像上的最小面积(像素²), 太小说明角点是乱的
MIN_QUAD_AREA_PX = 200.0

#———————————————————————————————— 识别参数 ————————————————————————————————
# ROI 按检测框尺寸自适应外扩: 距离远时框小, 固定像素会把整幅画面都包进来
ROI_MARGIN_RATIO = 0.35
ROI_MARGIN_MIN_PX = 10
ROI_MARGIN_MAX_PX = 80

# ROI 太小说明检测框本身就有问题, 不做细化
MIN_ROI_SIDE_PX = 24

# 每种二值化最多取几个轮廓参与评选
CONTOURS_PER_METHOD = 3

# 轮廓面积下限(像素²), 再小就是噪点
MIN_CONTOUR_AREA_PX = 60.0

# 候选面积相对检测框面积的范围: 差太多说明抓到的不是框里的那个数字
AREA_RATIO_MIN = 0.25
AREA_RATIO_MAX = 2.50

# 候选中心相对检测框中心的偏移上限(占检测框对角线比例)
SHIFT_RATIO_MAX = 0.35

# 最短边 / 最长边 的下限: 数字斜着看时外接矩形会很扁, 但不能扁到退化成一条线
EDGE_RATIO_MIN = 0.10

# 代价 = 中心偏移 + 权重 * |ln(面积比)|, 越小越贴近检测框圈住的东西
COST_AREA_WEIGHT = 0.50

# 代价上限, 超过就认为整张 ROI 里没有像样的数字, 原样用 YOLO 的角点
MAX_COST = 0.70

#———————————————————————————————— EKF 参数 ————————————————————————————————
# 装甲板数量与到整车旋转中心的水平半径(单位: 米)
ARMOR_NUM = 4
DEFAULT_ARMOR_RADIUS = 0.30
# 安装仰角(单位: 度)
ARMOR_PITCH_DEG = 15.0

# 初始状态协方差, 状态顺序:
# [中心x, vx, 中心y, vy, 中心z, vz, 角度, 角速度]
INITIAL_COVARIANCE = np.diag(
    [
        1.0,    # 中心 x
        64.0,   # 中心 vx
        1.0,    # 中心 y
        64.0,   # 中心 vy
        1.0,    # 中心 z
        64.0,   # 中心 vz
        0.4,    # 角度
        110.0,  # 角速度
    ]
).astype(np.float64)

# 运动过程噪声
PROCESS_ACCEL_VAR = 100.0
PROCESS_ANGULAR_ACCEL_VAR = 400.0

# 测量噪声基数: [视线方位角, 视线俯仰角, 距离, 装甲板角度]
BEARING_VAR_BASE = 4.0e-3
DISTANCE_VAR_BASE = 4.0e-2
ARMOR_YAW_VAR_BASE = 5.0e-2

# 距离方差随观测角变差: 正对时投影面积最大, 侧对时只剩一条边
MIN_FACE_SQ = 0.02

# 装甲板角度方差随距离增大
ARMOR_YAW_VAR_PER_METER = 2.0e-2

# 重投影误差的放大尺度(像素), 拟合越差越不可信
REPROJECTION_ERROR_SCALE_PX = 2.0

# 单步预测的最大时长, 超过该时长的间隔不再相信运动模型
MAX_PREDICT_DT = 0.1

# 连续无有效检测超过该时长即认为目标丢失
LOST_TIMEOUT_S = 0.3

# 马氏距离门限, 超过即认为该检测不属于当前目标
MATCH_GATE_CHI2 = 15.0

# 发散判据
OMEGA_MAX = 40.0

ARMOR_PITCH_RAD = math.radians(ARMOR_PITCH_DEG)

#———————————————————————————————— 显示 ————————————————————————————————
WINDOW_NAME = "ekf"
DISPLAY_WIDTH = 960
DISPLAY_HEIGHT = 720

HUD_FONT_SCALE = 0.55

# 调试面板里每种二值化的缩略图尺寸
PANEL_TILE_WIDTH = 150
PANEL_TILE_HEIGHT = 110

METHOD_NAMES = ("adaptive", "otsu_inv", "otsu", "canny")
#—————————————————————————————————————————————————————————————————————————


def _wrap_angle(angle):
    """把角度限制到 [-pi, pi]"""
    return math.atan2(math.sin(angle), math.cos(angle))


def _rotation_z(angle):
    """绕 z 轴旋转, z 是竖直方向"""
    cos = math.cos(angle)
    sin = math.sin(angle)
    return np.array(
        [
            [cos, -sin, 0.0],
            [sin, cos, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _rotation_y(angle):
    """绕 y 轴旋转, y 是横向"""
    cos = math.cos(angle)
    sin = math.sin(angle)
    return np.array(
        [
            [cos, 0.0, sin],
            [0.0, 1.0, 0.0],
            [-sin, 0.0, cos],
        ],
        dtype=np.float64,
    )


#———————————————————————————————— 坐标换序 ————————————————————————————————
# 相机: (右, 下, 前)  EKF: (前, 右, 下)
def to_ekf_axis(vector):
    """相机向量 -> EKF 向量"""
    return np.array(
        [vector[2], vector[0], vector[1]],
        dtype=np.float64,
    )


def to_camera_axis(vector):
    """EKF 向量 -> 相机向量"""
    return np.array(
        [vector[1], vector[2], vector[0]],
        dtype=np.float64,
    )


def to_ekf_rotation(R_armor2camera):
    """相机旋转矩阵 -> EKF 旋转矩阵(交换行)"""
    return R_armor2camera[[2, 0, 1], :]


def to_camera_rotation(R_armor2ekf):
    """EKF 旋转矩阵 -> 相机旋转矩阵(交换行)"""
    return R_armor2ekf[[1, 2, 0], :]
#—————————————————————————————————————————————————————————————————————————


class TrackResult:
    """EKF 推出的整车四块装甲板位姿"""

    def __init__(self, matched_id, plates):
        # 当前实际匹配上的装甲板编号
        self.matched_id = matched_id
        # 四块装甲板的 (R_armor2ekf, T_armor2ekf), 下标就是装甲板编号
        self.plates = plates


class ArmorTracker:
    """整车扩展卡尔曼滤波器"""

    def __init__(self, armor_radius=DEFAULT_ARMOR_RADIUS, armor_num=ARMOR_NUM):
        self.armor_num = armor_num
        # 半径是常量参数, 不进状态
        # 它和装甲板沿法线方向的位置是退化的, 放进状态会被相机运动带着跑
        self.radius = float(armor_radius)

        # 状态顺序: [cx, vx, cy, vy, cz, vz, 角度, 角速度]
        self.x = np.zeros(8, dtype=np.float64)
        self.P = np.eye(8, dtype=np.float64)

        self.initialized = False
        self.last_timestamp = None
        self.last_measurement_timestamp = None
        self.last_armor_id = 0
        self.last_result = None

    def reset(self):
        """丢弃全部状态, 回到未初始化"""
        self.x = np.zeros(8, dtype=np.float64)
        self.P = np.eye(8, dtype=np.float64)
        self.initialized = False
        self.last_timestamp = None
        self.last_measurement_timestamp = None
        self.last_armor_id = 0
        self.last_result = None

    def _armor_angle(self, state, armor_id):
        """装甲板外法线在水平面内的方向角"""
        return _wrap_angle(
            state[6] + armor_id * 2.0 * math.pi / self.armor_num
        )

    def _armor_position(self, state, armor_id):
        """根据整车状态计算指定装甲板的位置"""
        angle = self._armor_angle(state, armor_id)

        # 装甲板 x 轴是外法线, 所以装甲板位置 = 中心 + 半径 * 外法线
        return np.array(
            [
                state[0] + self.radius * math.cos(angle),
                state[2] + self.radius * math.sin(angle),
                state[4],
            ],
            dtype=np.float64,
        )

    def _measurement_from_state(self, state, armor_id):
        """把整车状态转换为四维观测"""
        x, y, z = self._armor_position(state, armor_id)

        horizontal_sq = x * x + y * y
        horizontal = math.sqrt(max(horizontal_sq, 1e-12))
        distance = math.sqrt(max(horizontal_sq + z * z, 1e-12))

        return np.array(
            [
                math.atan2(y, x),
                math.atan2(z, horizontal),
                distance,
                self._armor_angle(state, armor_id),
            ],
            dtype=np.float64,
        )

    @staticmethod
    def _measurement_from_pnp(position, yaw):
        """把一帧 PnP 结果转换为四维观测"""
        x, y, z = position

        horizontal_sq = x * x + y * y
        horizontal = math.sqrt(max(horizontal_sq, 1e-12))
        distance = math.sqrt(max(horizontal_sq + z * z, 1e-12))

        return np.array(
            [
                math.atan2(y, x),
                math.atan2(z, horizontal),
                distance,
                yaw,
            ],
            dtype=np.float64,
        )

    def _measurement_jacobian(self, state, armor_id):
        """计算观测函数对 8 维状态的雅可比矩阵"""
        angle = self._armor_angle(state, armor_id)

        sin_angle = math.sin(angle)
        cos_angle = math.cos(angle)

        x, y, z = self._armor_position(state, armor_id)
        rho_sq = max(x * x + y * y, 1e-12)
        rho = math.sqrt(rho_sq)
        distance = math.sqrt(max(rho_sq + z * z, 1e-12))

        dx_da = -self.radius * sin_angle
        dy_da = self.radius * cos_angle

        # 前三个状态输出是装甲板 x/y/z, 第四个输出是装甲板角度
        H_xyz_angle = np.zeros((4, 8), dtype=np.float64)
        H_xyz_angle[0, 0] = 1.0
        H_xyz_angle[0, 6] = dx_da
        H_xyz_angle[1, 2] = 1.0
        H_xyz_angle[1, 6] = dy_da
        H_xyz_angle[2, 4] = 1.0
        H_xyz_angle[3, 6] = 1.0

        # [x, y, z] -> [视线方位角, 视线俯仰角, 距离]
        one_plus_slope_sq = 1.0 + z * z / rho_sq

        H_ypd_xyz = np.array(
            [
                [-y / rho_sq, x / rho_sq, 0.0],
                [
                    -x * z / (one_plus_slope_sq * rho_sq * rho),
                    -y * z / (one_plus_slope_sq * rho_sq * rho),
                    1.0 / (one_plus_slope_sq * rho),
                ],
                [x / distance, y / distance, z / distance],
            ],
            dtype=np.float64,
        )

        H_ypda_xyz = np.zeros((4, 4), dtype=np.float64)
        H_ypda_xyz[:3, :3] = H_ypd_xyz
        H_ypda_xyz[3, 3] = 1.0

        return H_ypda_xyz @ H_xyz_angle

    def _measurement_noise(self, measurement, reprojection_error_px):
        """
        动态测量协方差

        距离方差随观测角变化: 正对时投影面积最大, 侧对时只剩一条边, 最不可信;
        装甲板角度方差随距离增大;
        重投影误差越大, 整条测量越不可信
        """
        los_yaw, _, distance, armor_yaw = measurement

        # delta = 0 表示装甲板正对己方
        delta = _wrap_angle(armor_yaw - los_yaw - math.pi)
        face_sq = math.cos(delta) ** 2

        distance_var = DISTANCE_VAR_BASE / max(face_sq, MIN_FACE_SQ)
        armor_yaw_var = (
            ARMOR_YAW_VAR_BASE + ARMOR_YAW_VAR_PER_METER * distance
        )

        scale = 1.0 + (
            float(reprojection_error_px) / REPROJECTION_ERROR_SCALE_PX
        ) ** 2

        return np.diag(
            [
                BEARING_VAR_BASE,
                BEARING_VAR_BASE,
                distance_var,
                armor_yaw_var,
            ]
        ) * scale

    def _predict(self, dt):
        """用匀速运动模型推进状态和协方差"""
        dt = min(max(float(dt), 0.0), MAX_PREDICT_DT)
        if dt <= 0.0:
            return

        F = np.eye(8, dtype=np.float64)
        F[0, 1] = dt
        F[2, 3] = dt
        F[4, 5] = dt
        F[6, 7] = dt

        a = dt ** 4 / 4.0
        b = dt ** 3 / 2.0
        c = dt ** 2

        Q = np.zeros((8, 8), dtype=np.float64)
        for position_index, velocity_index in ((0, 1), (2, 3), (4, 5)):
            Q[position_index, position_index] = a * PROCESS_ACCEL_VAR
            Q[position_index, velocity_index] = b * PROCESS_ACCEL_VAR
            Q[velocity_index, position_index] = b * PROCESS_ACCEL_VAR
            Q[velocity_index, velocity_index] = c * PROCESS_ACCEL_VAR

        Q[6, 6] = a * PROCESS_ANGULAR_ACCEL_VAR
        Q[6, 7] = b * PROCESS_ANGULAR_ACCEL_VAR
        Q[7, 6] = b * PROCESS_ANGULAR_ACCEL_VAR
        Q[7, 7] = c * PROCESS_ANGULAR_ACCEL_VAR

        self.x = F @ self.x
        self.x[6] = _wrap_angle(self.x[6])
        self.P = F @ self.P @ F.T + Q

    def _initialize(self, position, yaw):
        """用一帧 PnP 结果初始化整车状态"""
        angle = yaw

        self.x = np.array(
            [
                position[0] - self.radius * math.cos(angle),
                0.0,
                position[1] - self.radius * math.sin(angle),
                0.0,
                position[2],
                0.0,
                angle,
                0.0,
            ],
            dtype=np.float64,
        )
        self.P = INITIAL_COVARIANCE.copy()
        self.initialized = True
        self.last_armor_id = 0

    def _residual(self, measurement, armor_id):
        """返回该装甲板编号下的新息与观测矩阵"""
        predicted = self._measurement_from_state(self.x, armor_id)
        residual = measurement - predicted
        residual[0] = _wrap_angle(residual[0])
        residual[1] = _wrap_angle(residual[1])
        residual[3] = _wrap_angle(residual[3])
        return residual, self._measurement_jacobian(self.x, armor_id)

    def _match(self, measurement, noise, used_armor_ids):
        """返回马氏距离最小的 (装甲板编号, 距离平方), 没有可选编号返回 (None, inf)"""
        best_id = None
        best_distance_sq = float("inf")

        for armor_id in range(self.armor_num):
            if armor_id in used_armor_ids:
                continue

            residual, H = self._residual(measurement, armor_id)
            S = H @ self.P @ H.T + noise

            try:
                distance_sq = float(residual @ np.linalg.solve(S, residual))
            except np.linalg.LinAlgError:
                continue

            if distance_sq < best_distance_sq:
                best_distance_sq = distance_sq
                best_id = armor_id

        return best_id, best_distance_sq

    def _apply_update(self, measurement, noise, armor_id):
        """用一条测量更新状态"""
        residual, H = self._residual(measurement, armor_id)
        S = H @ self.P @ H.T + noise

        try:
            K = np.linalg.solve(S, H @ self.P).T
        except np.linalg.LinAlgError:
            return

        identity = np.eye(8, dtype=np.float64)
        self.x = self.x + K @ residual
        self.x[6] = _wrap_angle(self.x[6])

        I_KH = identity - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ noise @ K.T
        self.P = (self.P + self.P.T) * 0.5

    def _diverged(self):
        """状态或协方差已经不可信"""
        if not np.isfinite(self.x).all() or not np.isfinite(self.P).all():
            return True

        if abs(self.x[7]) > OMEGA_MAX:
            return True

        return False

    def _result(self):
        """把当前状态整理成四块装甲板的位姿"""
        plates = []
        for armor_id in range(self.armor_num):
            # 装甲板外法线绕 z 轴转到 angle, 再叠加固定的安装仰角
            plates.append(
                (
                    _rotation_z(self._armor_angle(self.x, armor_id))
                    @ _rotation_y(ARMOR_PITCH_RAD),
                    self._armor_position(self.x, armor_id),
                )
            )
        return TrackResult(self.last_armor_id, plates)

    def update(self, timestamp, detections):
        """
        输入该帧全部 PnP 结果, 返回滤波后的目标位姿

        detections 每一项是一块装甲板的 (位置, 角度, 重投影误差),
        位置与角度都在 EKF 坐标系下; 按重投影误差从小到大依次更新,
        每块板子在所有空闲编号里挑马氏距离最小的那个

        没有任何可用结果时继续按运动模型预测, 超过 LOST_TIMEOUT_S 仍无检测
        则丢弃全部状态并返回 None
        """
        timestamp = float(timestamp)

        # 乱序保护: 时间倒退的帧直接忽略
        if self.last_timestamp is not None and timestamp <= self.last_timestamp:
            return self.last_result

        if self.initialized:
            self._predict(timestamp - self.last_timestamp)
        self.last_timestamp = timestamp

        items = sorted(detections or [], key=lambda item: item[2])
        used_armor_ids = set()

        if not self.initialized:
            if not items:
                return None

            # 用重投影误差最小的那块初始化
            self._initialize(items[0][0], items[0][1])
            self.last_measurement_timestamp = timestamp
            used_armor_ids.add(self.last_armor_id)
            items = items[1:]

        # 逐块匹配: 每更新一块都用更新后的状态预测下一块
        for position, yaw, error_px in items:
            measurement = self._measurement_from_pnp(position, yaw)
            noise = self._measurement_noise(measurement, error_px)

            armor_id, distance_sq = self._match(
                measurement,
                noise,
                used_armor_ids,
            )
            if armor_id is None or distance_sq > MATCH_GATE_CHI2:
                continue

            self._apply_update(measurement, noise, armor_id)
            used_armor_ids.add(armor_id)
            self.last_armor_id = armor_id
            self.last_measurement_timestamp = timestamp

            if self._diverged():
                self.reset()
                return None

        if self.last_measurement_timestamp is not None:
            if timestamp - self.last_measurement_timestamp > LOST_TIMEOUT_S:
                self.reset()
                return None

        if not self.initialized:
            return None

        self.last_result = self._result()
        return self.last_result


#———————————————————————————————— PnP 解算 ————————————————————————————————
def _least_squares_plan(ideal_points):
    """
    四个角点给出的方程对平移是线性的, 而且系数只跟图像坐标有关

    投影可以写成 K (R P + t) = w (u, v, 1), 令 q = K t, 每个角点给两行:
        [1, 0, -u] q = -m0 + u * m2
        [0, 1, -v] q = -m1 + v * m2
    这里把 3x8 的伪逆一次算好, 后面枚举 181 个朝向时每个朝向只剩一次乘向量
    """
    u = ideal_points[:, 0]
    v = ideal_points[:, 1]

    A = np.zeros((2 * len(u), 3), dtype=np.float64)
    A[0::2, 0] = 1.0
    A[0::2, 2] = -u
    A[1::2, 1] = 1.0
    A[1::2, 2] = -v

    pinv = np.linalg.pinv(A)
    # q = K t, 这里把 K 的逆提前乘进去, 乘向量出来直接就是 t
    return u, v, pinv, INVERSE_CAMERA_MATRIX @ pinv


def _build_yaw_poses():
    """
    枚举用的旋转矩阵只跟角度有关, 每帧都一样, 预先算好并堆成数组

    返回 (所有朝向的旋转矩阵, 所有朝向下 K R P 的逐点结果)
    """
    rotations = []
    projected = []
    step = max(int(YAW_STEP_DEG), 1)

    for offset in range(-int(YAW_RANGE_DEG), int(YAW_RANGE_DEG) + 1, step):
        # 正对相机时朝向是 pi, 在此基础上左右各偏 offset 度
        psi = math.pi + math.radians(offset)
        R_armor2camera = to_camera_rotation(
            _rotation_z(psi) @ _rotation_y(ARMOR_PITCH_RAD)
        )
        rotations.append(R_armor2camera)
        projected.append((CAMERA_MATRIX @ R_armor2camera @ OBJECT_POINTS.T).T)

    return np.array(rotations), np.array(projected)


YAW_ROTATIONS, YAW_PROJECTED = _build_yaw_poses()


def solve_armor(image_points):
    """
    暴力选举: 枚举装甲板朝向, 每个朝向解出平移, 取重投影误差最小的那个,
    再用它当前值放开全部姿态精修一次

    1.不直接用 solvePnP 是因为平面四点的解对噪声很敏感, 板子侧过去时容易解出离谱的位姿;
      这里朝向是枚举出来的, 只解平移, 误差曲线连续, 最优解稳定得多
    2.枚举只搜 yaw, 而车上板子还有几度的滚转和俯仰偏差, 所以最后要用 solvePnP 精修,
      否则误差卡在门限上整块板会被丢掉
    3.全部朝向一次性向量化算完: 181 个朝向逐个循环要 3 ms, 一帧几块板就吃掉几十毫秒

    返回 (平均重投影误差, R_armor2camera, T_armor2camera), 没有可用解返回 None
    """
    # 先按畸变把角点校正成理想针孔模型的坐标, 后面全部在理想针孔模型里比较
    ideal_points = cv2.undistortPoints(
        image_points.reshape(-1, 1, 2),
        CAMERA_MATRIX,
        DISTORTION_COEFFS,
        P=CAMERA_MATRIX,
    ).reshape(-1, 2)

    u, v, pinv, translation_pinv = _least_squares_plan(ideal_points)

    # 每个角点两行方程的右端项, 所有朝向一起拼
    rhs = np.empty((len(YAW_PROJECTED), 2 * len(u)), dtype=np.float64)
    rhs[:, 0::2] = u * YAW_PROJECTED[:, :, 2] - YAW_PROJECTED[:, :, 0]
    rhs[:, 1::2] = v * YAW_PROJECTED[:, :, 2] - YAW_PROJECTED[:, :, 1]

    with np.errstate(divide="ignore", invalid="ignore"):
        # K (R P + t), 第三个分量就是角点在相机系下的深度
        homogeneous = YAW_PROJECTED + (pinv @ rhs.T).T[:, None, :]
        depth = homogeneous[:, :, 2]
        pixel_points = homogeneous[:, :, :2] / depth[:, :, None]
        errors = np.linalg.norm(pixel_points - ideal_points, axis=2).mean(axis=1)

        translations = (translation_pinv @ rhs.T).T
        # 外法线必须朝向相机
        normals = (YAW_ROTATIONS[:, :, 0] * translations).sum(axis=1)

    valid = (
        np.isfinite(errors)
        & np.all(depth > 0.0, axis=1)
        & (normals < 0.0)
    )
    if not valid.any():
        return None

    # 这里先不放误差门限: 枚举只搜 yaw, 板子有几度滚转时枚举解本身就偏大,
    # 门限留到精修之后再判
    index = int(np.argmin(np.where(valid, errors, np.inf)))
    best = (
        float(errors[index]),
        YAW_ROTATIONS[index].copy(),
        translations[index].copy(),
    )

    refined = _refine(image_points, best)
    if refined is not None:
        return refined

    # 精修失败, 只有枚举解本身达标才用
    if best[0] <= MEAN_REPROJECTION_ERROR_LIMIT_PX:
        return best

    return None


def _refine(image_points, solution):
    """
    用暴力选举的结果做初值, 放开全部姿态精修一次

    枚举只搜了 yaw, 而实际车上的板子还有几度的滚转和俯仰误差(S120 允许 5°),
    不精修的话重投影误差会卡在门限上, 干脆整块丢掉

    返回 (平均重投影误差, R_armor2camera, T_armor2camera), 精修失败或变差返回 None
    """
    mean_error, R_armor2camera, T_armor2camera = solution

    ok, rvec, tvec = cv2.solvePnP(
        OBJECT_POINTS.astype(np.float32),
        image_points.reshape(-1, 1, 2).astype(np.float32),
        CAMERA_MATRIX,
        DISTORTION_COEFFS,
        cv2.Rodrigues(R_armor2camera)[0],
        np.asarray(T_armor2camera, dtype=np.float64).reshape(3, 1),
        useExtrinsicGuess=True,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return None

    T_refined = np.asarray(tvec).reshape(3)
    if T_refined[2] <= 0.0:
        return None

    projected, _ = cv2.projectPoints(
        OBJECT_POINTS,
        rvec,
        T_refined,
        CAMERA_MATRIX,
        DISTORTION_COEFFS,
    )
    corner_errors = np.linalg.norm(
        projected.reshape(-1, 2) - image_points,
        axis=1,
    )
    refined_error = float(np.mean(corner_errors))

    # 精修之后误差必须更小, 否则保留枚举出来的那个解
    if not np.isfinite(refined_error) or refined_error >= mean_error:
        return None
    if refined_error > MEAN_REPROJECTION_ERROR_LIMIT_PX:
        return None
    if float(np.max(corner_errors)) > MAX_SINGLE_CORNER_ERROR_LIMIT_PX:
        return None

    R_refined, _ = cv2.Rodrigues(rvec)
    return refined_error, R_refined, T_refined


def build_detection(corners):
    """
    把一块装甲板的角点变成 EKF 能吃的检测

    返回 (位置, 角度, 重投影误差), 解不出来返回 None
    """
    image_points = np.asarray(corners, dtype=np.float64)
    if cv2.contourArea(image_points.astype(np.float32)) < MIN_QUAD_AREA_PX:
        return None

    solution = solve_armor(image_points)
    if solution is None:
        return None

    mean_error, R_armor2camera, T_armor2camera = solution
    R_armor2ekf = to_ekf_rotation(R_armor2camera)

    # 状态里的角度是外法线的方向, 而 PnP 解出的 yaw 是外法线的反方向, 相差 pi
    yaw = _wrap_angle(
        math.atan2(-R_armor2ekf[1, 0], -R_armor2ekf[0, 0]) + math.pi
    )
    return to_ekf_axis(T_armor2camera), yaw, mean_error


#———————————————————————————————— 识别 ————————————————————————————————
def _roi_bounds(box, width, height):
    """按检测框外扩出一个 ROI, 返回裁到画面内的 (x0, y0, x1, y1)"""
    size = float(max(box[2] - box[0], box[3] - box[1]))
    margin = int(round(np.clip(size * ROI_MARGIN_RATIO, ROI_MARGIN_MIN_PX, ROI_MARGIN_MAX_PX)))

    x0 = max(int(box[0]) - margin, 0)
    y0 = max(int(box[1]) - margin, 0)
    x1 = min(int(box[2]) + margin + 1, width)
    y1 = min(int(box[3]) + margin + 1, height)
    return x0, y0, x1, y1


def _binarize(gray):
    """
    四种二值化, 覆盖亮数字、暗数字和低对比度只剩边缘三种情况

    自适应阈值的窗口按 ROI 尺寸缩放: 窗口比数字还大时它会退化成全局阈值
    """
    block = int(np.clip(min(gray.shape[:2]) // 4, 11, 51)) | 1

    yield "adaptive", cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
        block, -6,
    )
    yield "otsu_inv", cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )[1]
    yield "otsu", cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )[1]
    yield "canny", cv2.dilate(
        cv2.Canny(gray, 40, 120), np.ones((3, 3), np.uint8)
    )


def _quad_from_contour(contour):
    """数字的最小外接矩形, 返回四个顶点; 轮廓退化成一条线时返回 None"""
    rectangle = cv2.minAreaRect(contour)
    if rectangle[1][0] < 1.0 or rectangle[1][1] < 1.0:
        return None
    return cv2.boxPoints(rectangle).astype(np.float64)


def _evaluate(quad, reference):
    """算一个候选的代价, 不合格返回 None"""
    area = abs(cv2.contourArea(quad.astype(np.float32)))
    reference_area = abs(cv2.contourArea(reference.astype(np.float32)))
    if area <= 0.0 or reference_area <= 0.0:
        return None

    area_ratio = area / reference_area
    if not AREA_RATIO_MIN <= area_ratio <= AREA_RATIO_MAX:
        return None

    diagonal = float(np.linalg.norm(reference.max(axis=0) - reference.min(axis=0)))
    shift = float(np.linalg.norm(quad.mean(axis=0) - reference.mean(axis=0)))
    shift_ratio = shift / max(diagonal, 1e-6)
    if shift_ratio > SHIFT_RATIO_MAX:
        return None

    edges = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)
    if edges.min() / max(edges.max(), 1e-6) < EDGE_RATIO_MIN:
        return None

    return {
        "cost": shift_ratio + COST_AREA_WEIGHT * abs(math.log(area_ratio)),
        "quad": quad,
        "area_ratio": area_ratio,
        "shift_ratio": shift_ratio,
    }


def _best_candidate(gray, reference):
    """
    每种二值化各挑一个最贴近检测框的外接矩形

    返回 [(方法名, 二值图, 候选或 None)], 候选里含代价和四边形
    """
    results = []

    for name, binary in _binarize(gray):
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:CONTOURS_PER_METHOD]

        best = None
        for contour in contours:
            if cv2.contourArea(contour) < MIN_CONTOUR_AREA_PX:
                continue

            quad = _quad_from_contour(contour)
            if quad is None:
                continue

            candidate = _evaluate(quad, reference)
            if candidate is None:
                continue
            if best is None or candidate["cost"] < best["cost"]:
                best = candidate

        results.append((name, binary, best))

    return results


def refine_corners(frame, box, corners, forced_method=None, want_panel=False):
    """
    用检测框外扩出 ROI, 在里面找数字的最小外接矩形
    找不到像样的就原样返回 YOLO 的角点

    返回 (四边形, 诊断信息, 调试面板数据)
    """
    points = np.asarray(corners, dtype=np.float64)
    if forced_method == "off":
        return points, {"method": "off", "cost": 0.0, "accept": False}, None

    height, width = frame.shape[:2]
    x0, y0, x1, y1 = _roi_bounds(box, width, height)

    if x1 - x0 < MIN_ROI_SIDE_PX or y1 - y0 < MIN_ROI_SIDE_PX:
        return points, {"method": "roi", "cost": 0.0, "accept": False}, None

    gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    reference = points - np.array([x0, y0], dtype=np.float64)
    results = _best_candidate(gray, reference)

    best_name = None
    best = None
    for name, _, candidate in results:
        if forced_method is not None and name != forced_method:
            continue
        if candidate is None:
            continue
        # 用严格小于, 代价打平时优先靠前的方法, 免得绿框在几帧之间来回跳颜色
        if best is None or candidate["cost"] < best["cost"]:
            best_name = name
            best = candidate

    panel = None
    if want_panel:
        panel = {"gray": gray, "results": results, "chosen": best_name}

    if best is None:
        return points, {"method": "none", "cost": 0.0, "accept": False}, panel

    info = {
        "method": best_name,
        "cost": best["cost"],
        "area_ratio": best["area_ratio"],
        "shift_ratio": best["shift_ratio"],
        "accept": best["cost"] <= MAX_COST,
    }

    if not info["accept"]:
        return points, info, panel

    quad = best["quad"] + np.array([x0, y0], dtype=np.float64)
    return armorDetector.order_corners(quad).astype(np.float64), info, panel


#———————————————————————————————— 画面绘制 ————————————————————————————————
def draw_quad(image, quad, color, thickness=2):
    """画一个四边形"""
    points = np.asarray(quad, dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(image, [points], True, color, thickness, cv2.LINE_AA)


def draw_detection(image, box, corners, refined, info):
    """检测框用细线, YOLO 关键点用红点, 细化后的四边形用绿线"""
    cv2.rectangle(
        image,
        (int(box[0]), int(box[1])),
        (int(box[2]), int(box[3])),
        (255, 128, 0),
        1,
        cv2.LINE_AA,
    )

    for index, point in enumerate(np.asarray(corners, dtype=np.float64)):
        center = (int(point[0]), int(point[1]))
        cv2.circle(image, center, 3, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(
            image, str(index), (center[0] + 4, center[1] - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA,
        )

    if info["accept"]:
        draw_quad(image, refined, (0, 255, 0), 2)
    else:
        draw_quad(image, corners, (0, 255, 255), 1)


def draw_panel(image, panel):
    """
    把 ROI 和四种二值化结果贴在画面左下角

    每块缩略图上画出该方法自己挑出来的矩形: 最终采用的那条是绿线, 其余是橙线
    """
    if panel is None:
        return

    gray = panel["gray"]
    roi_height, roi_width = gray.shape[:2]
    scale = np.array(
        [PANEL_TILE_WIDTH / roi_width, PANEL_TILE_HEIGHT / roi_height],
        dtype=np.float64,
    )

    tiles = [("gray", cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), None)]
    for name, binary, candidate in panel["results"]:
        tiles.append((name, cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR), candidate))

    height, width = image.shape[:2]
    top = height - PANEL_TILE_HEIGHT

    for index, (name, tile, candidate) in enumerate(tiles):
        x = index * PANEL_TILE_WIDTH
        # 画面比面板窄时后面几块直接不画, 不能贴越界
        if x + PANEL_TILE_WIDTH > width:
            break

        tile = cv2.resize(tile, (PANEL_TILE_WIDTH, PANEL_TILE_HEIGHT))

        if candidate is not None:
            color = (0, 255, 0) if name == panel["chosen"] else (0, 180, 255)
            points = (candidate["quad"] * scale).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(tile, [points], True, color, 1, cv2.LINE_AA)

        image[top:top + PANEL_TILE_HEIGHT, x:x + PANEL_TILE_WIDTH] = tile

        label = name if candidate is None else "%s %.2f" % (name, candidate["cost"])
        cv2.putText(
            image, label, (x + 4, top + 13),
            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 3, cv2.LINE_AA,
        )
        cv2.putText(
            image, label, (x + 4, top + 13),
            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 0), 1, cv2.LINE_AA,
        )


def draw_plate(image, R_armor2ekf, T_armor2ekf, color):
    """把一块装甲板的位姿投回图像并列出来"""
    R_armor2camera = to_camera_rotation(R_armor2ekf)
    T_armor2camera = to_camera_axis(T_armor2ekf)

    # 落在相机后面的装甲板没有投影意义, 直接跳过
    if T_armor2camera[2] <= 0.0:
        return

    rvec, _ = cv2.Rodrigues(R_armor2camera)
    projected, _ = cv2.projectPoints(
        OBJECT_POINTS,
        rvec,
        T_armor2camera,
        CAMERA_MATRIX,
        DISTORTION_COEFFS,
    )
    points = projected.reshape(-1, 2).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(image, [points], True, color, 2, cv2.LINE_AA)

    center, _ = cv2.projectPoints(
        np.zeros((1, 3), dtype=np.float64),
        rvec,
        T_armor2camera,
        CAMERA_MATRIX,
        DISTORTION_COEFFS,
    )
    center_x, center_y = center.reshape(2)
    cv2.circle(image, (int(center_x), int(center_y)), 6, color, -1)


def draw_model(image, track_result):
    """画出 EKF 推出的四块装甲板, 统一用浅紫色"""
    # OpenCV 是 BGR 顺序: 这里是 (B=255, G=140, R=205), 对应的 RGB 是 (205, 140, 255)
    for R_armor2ekf, T_armor2ekf in track_result.plates:
        draw_plate(image, R_armor2ekf, T_armor2ekf, (255, 140, 205))


def draw_hud(image, lines):
    """黑底描边写字, 避免白字落在亮处看不清"""
    for index, text in enumerate(lines):
        origin = (12, 26 + index * 22)
        cv2.putText(
            image, text, origin, cv2.FONT_HERSHEY_SIMPLEX,
            HUD_FONT_SCALE, (0, 0, 0), 4, cv2.LINE_AA,
        )
        cv2.putText(
            image, text, origin, cv2.FONT_HERSHEY_SIMPLEX,
            HUD_FONT_SCALE, (255, 255, 255), 1, cv2.LINE_AA,
        )
#—————————————————————————————————————————————————————————————————————————


def put_latest(target_queue, item):
    """只保留最新的一帧, 不积压旧画面"""
    try:
        target_queue.put_nowait(item)
        return
    except queue.Full:
        pass

    try:
        target_queue.get_nowait()
    except queue.Empty:
        pass

    target_queue.put_nowait(item)


def camera_worker(frame_queue, stop_event, error_queue):
    """独占 HikCamera, 只负责取流, 保证 SDK 内部队列不被堆积"""
    try:
        with HikCamera() as camera:
            while not stop_event.is_set():
                frame, timestamp = camera.read()
                if frame is None:
                    continue
                put_latest(frame_queue, (timestamp, frame))
    except Exception as exc:
        error_queue.put(f"[camera] {exc}")
        stop_event.set()


def main():
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, DISPLAY_WIDTH, DISPLAY_HEIGHT)

    frame_queue = queue.Queue(maxsize=1)
    error_queue = queue.Queue()
    stop_event = threading.Event()

    # YOLO 实例只在本线程使用
    detector = armorDetector()
    detector.warmup()
    print("[init] YOLO 就绪, 等待相机画面", flush=True)

    tracker = ArmorTracker()

    camera_thread = threading.Thread(
        target=camera_worker,
        args=(frame_queue, stop_event, error_queue),
        name="camera",
        daemon=True,
    )
    camera_thread.start()

    show_panel = True
    refine_enabled = True
    filter_enabled = True
    forced_method = None

    frame_count = 0
    fps_value = 0.0
    fps_time = cv2.getTickCount()

    try:
        while True:
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord("q"):
                break
            if key == ord("d"):
                show_panel = not show_panel
            if key == ord("r"):
                refine_enabled = not refine_enabled
            if key == ord("k"):
                filter_enabled = not filter_enabled
                tracker.reset()
            if ord("0") <= key <= ord("4"):
                index = key - ord("0")
                forced_method = None if index == 0 else METHOD_NAMES[index - 1]

            try:
                message = error_queue.get_nowait()
            except queue.Empty:
                pass
            else:
                print(message)
                break

            try:
                timestamp, frame = frame_queue.get(timeout=0.02)
            except queue.Empty:
                continue

            lines = []
            detections = []
            drawn = []

            for order, (box, corners) in enumerate(detector.detect_with_boxes(frame)):
                # 调试面板只画第一块, 多了画面放不下
                refined, info, panel = refine_corners(
                    frame, box, corners,
                    forced_method if refine_enabled else "off",
                    show_panel and order == 0,
                )
                drawn.append((box, corners, refined, info))

                if order == 0:
                    draw_panel(frame, panel)

                detection = build_detection(refined)
                if detection is not None:
                    detections.append(detection)

                lines.append(
                    "#%d %-8s %s cost %.2f area %.2f shift %.2f pnp %s"
                    % (
                        order,
                        info["method"],
                        "OK" if info["accept"] else "--",
                        info["cost"],
                        info.get("area_ratio", 0.0),
                        info.get("shift_ratio", 0.0),
                        "yes" if detection is not None else "no ",
                    )
                )

            for box, corners, refined, info in drawn:
                draw_detection(frame, box, corners, refined, info)

            track_result = None
            if filter_enabled:
                track_result = tracker.update(timestamp, detections)
                if track_result is not None:
                    draw_model(frame, track_result)
                    matched = track_result.plates[track_result.matched_id][1]
                    lines.append(
                        "id %d  x %+.2f y %+.2f z %+.2f  yaw %+.1f"
                        % (
                            track_result.matched_id,
                            matched[0], matched[1], matched[2],
                            math.degrees(tracker.x[6]),
                        )
                    )

            lines.insert(0, "FPS %5.1f  refine %s  filter %s  %s" % (
                fps_value,
                "on " if refine_enabled else "off",
                "on " if filter_enabled else "off",
                "auto" if forced_method is None else forced_method,
            ))

            frame_count += 1
            elapsed = (cv2.getTickCount() - fps_time) / cv2.getTickFrequency()
            if elapsed >= 0.5:
                fps_value = frame_count / elapsed
                frame_count = 0
                fps_time = cv2.getTickCount()

            draw_hud(frame, lines)
            cv2.imshow(WINDOW_NAME, frame)

    except KeyboardInterrupt:
        pass
    except Exception as exc:
        print(f"[ERROR] {exc}")
    finally:
        stop_event.set()

        if camera_thread.is_alive():
            camera_thread.join(timeout=1.0)

        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
