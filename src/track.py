# -*- coding: utf-8 -*-
import math
from dataclasses import dataclass

import numpy as np


"""
VehicleTracker 类在整车坐标系(vehicle)中对敌方整车状态做扩展卡尔曼滤波,
并把滤波结果转换回炮管坐标系(gimbal)输出

>> 传入: 时间戳, list[PnPResult(T_armor2vehicle, yaw_armor2vehicle, reprojection_error_px)],
        当前炮管坐标系相对整车坐标系的旋转 R_vehicle2gimbal
   输出: TrackResult(R_armor2gimbal, T_armor2gimbal) 或 None(目标丢失)

1.整个滤波过程都在不旋转的整车坐标系内完成, 己方炮管的转动不会污染整车速度估计
2.整车坐标系按规范定义: x 为最大效率方向(指向敌方), z 轴指向地心(向下)
3.装甲板正对己方时 yaw_armor2vehicle 为 0, 即外法线的反方向指向 +x;
  状态中的 angle 沿用外法线方向, 与 PnP 的 yaw 相差 pi, 在接口处换算
4.装甲板存在固定的 15° 安装仰角(规范 S120), 它只影响旋转矩阵, 不影响位置与 yaw
"""


#———————————————————————————————— 参数设置 ————————————————————————————————
# 装甲板到整车旋转中心的水平半径(单位: 米)
DEFAULT_ARMOR_RADIUS = 0.2

# 装甲板的固定安装仰角(单位: 弧度), 规范 S120
ARMOR_PITCH_RAD = math.radians(15.0)

# 装甲板数量
ARMOR_NUM = 4

# 炮管坐标系原点在整车坐标系中的位置
# 炮管, 相机, IMU 为一体结构, 相对整车静止, 因此按常量处理
T_GIMBAL2VEHICLE = np.zeros(3, dtype=np.float64)

# 初始状态协方差
INITIAL_COVARIANCE = np.diag(
    [
        1.0,    # 整车中心 x
        64.0,   # 整车中心 vx
        1.0,    # 整车中心 y
        64.0,   # 整车中心 vy
        1.0,    # 整车中心 z
        64.0,   # 整车中心 vz
        0.4,    # 整车旋转角 angle
        100.0,  # 整车角速度 omega
        1.0,    # 装甲板半径 radius
        1.0,    # 前后装甲板半径差 radius_diff
        1.0,    # 高低装甲板高度差 height_diff
    ]
).astype(np.float64)

# 运动过程噪声
PROCESS_ACCEL_VAR = 100.0
PROCESS_ANGULAR_ACCEL_VAR = 400.0

# 测量噪声基数: [视线方位角, 视线俯仰角, 距离, 装甲板 yaw]
BEARING_VAR_BASE = 4.0e-3
DISTANCE_VAR_BASE = 4.0e-2
ARMOR_YAW_VAR_BASE = 5.0e-2

# 距离方差随观测角变差: 正对时投影面积最大, 侧对时只剩一条边
MIN_FACE_SQ = 0.02

# 装甲板 yaw 方差随距离增大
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
RADIUS_MIN = 0.05
RADIUS_MAX = 0.5
OMEGA_MAX = 40.0
#——————————————————————————————————————————————————————————————————————————


def _wrap_angle(angle):
    """将角度限制到 [-pi, pi]"""
    return math.atan2(math.sin(angle), math.cos(angle))


def _rotation_z(angle):
    """绕 z 轴旋转"""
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
    """绕 y 轴旋转"""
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


@dataclass
class TrackResult:
    """滤波后当前匹配装甲板的位姿"""
    # 该帧时间戳(单位: 秒)
    timestamp: float

    # 装甲板在炮管坐标系中的旋转矩阵
    R_armor2gimbal: np.ndarray

    # 装甲板在炮管坐标系中的位置(单位: 米)
    T_armor2gimbal: np.ndarray

    # 整车速度(单位: 米/秒)
    velocity: np.ndarray

    # 整车角速度(单位: 弧度/秒)
    omega: float


class VehicleTracker:
    """整车扩展卡尔曼滤波器"""

    def __init__(
        self,
        armor_radius: float = DEFAULT_ARMOR_RADIUS,
        armor_num: int = ARMOR_NUM,
    ):
        self.armor_num = armor_num
        self.initial_radius = float(armor_radius)

        # 状态顺序: [cx, vx, cy, vy, cz, vz, angle, omega, radius, radius_diff, height_diff]
        self.x = np.zeros(11, dtype=np.float64)
        self.P = np.eye(11, dtype=np.float64)

        self.initialized = False
        self.last_timestamp = None
        self.last_measurement_timestamp = None
        self.last_armor_id = 0
        self.last_result = None

    def reset(self):
        """丢弃全部状态, 回到未初始化"""
        self.x = np.zeros(11, dtype=np.float64)
        self.P = np.eye(11, dtype=np.float64)
        self.initialized = False
        self.last_timestamp = None
        self.last_measurement_timestamp = None
        self.last_armor_id = 0
        self.last_result = None

    def _armor_xyz(self, state, armor_id):
        """根据整车状态计算指定装甲板的位置"""
        angle = _wrap_angle(
            state[6] + armor_id * 2.0 * math.pi / self.armor_num
        )
        use_extra = armor_id % 2 == 1
        radius = state[8] + (state[9] if use_extra else 0.0)
        height = state[4] + (state[10] if use_extra else 0.0)

        # 装甲板 x 轴是外法线, 所以装甲板位置 = 中心 + 半径 * 外法线
        armor_x = state[0] + radius * math.cos(angle)
        armor_y = state[2] + radius * math.sin(angle)
        armor_z = height
        return np.array([armor_x, armor_y, armor_z], dtype=np.float64)

    def _measurement_from_state(self, state, armor_id):
        """把整车状态转换为四维观测"""
        armor_xyz = self._armor_xyz(state, armor_id)
        x, y, z = armor_xyz

        horizontal_sq = x * x + y * y
        horizontal = math.sqrt(max(horizontal_sq, 1e-12))
        distance = math.sqrt(max(horizontal_sq + z * z, 1e-12))

        yaw = math.atan2(y, x)
        pitch = math.atan2(z, horizontal)
        armor_yaw = _wrap_angle(
            state[6] + armor_id * 2.0 * math.pi / self.armor_num
        )

        return np.array(
            [yaw, pitch, distance, armor_yaw],
            dtype=np.float64,
        )

    def _measurement_jacobian(self, state, armor_id):
        """计算观测函数对 11 维状态的雅可比矩阵"""
        angle = _wrap_angle(
            state[6] + armor_id * 2.0 * math.pi / self.armor_num
        )
        use_extra = armor_id % 2 == 1
        radius = state[8] + (state[9] if use_extra else 0.0)

        sin_angle = math.sin(angle)
        cos_angle = math.cos(angle)
        x, y, z = self._armor_xyz(state, armor_id)
        rho_sq = max(x * x + y * y, 1e-12)
        rho = math.sqrt(rho_sq)
        distance = math.sqrt(max(rho_sq + z * z, 1e-12))

        dx_da = -radius * sin_angle
        dy_da = radius * cos_angle
        dx_dr = cos_angle
        dy_dr = sin_angle

        # 前三个状态输出是装甲板 x/y/z, 第四个输出是装甲板角度
        H_xyz_angle = np.zeros((4, 11), dtype=np.float64)
        H_xyz_angle[0, 0] = 1.0
        H_xyz_angle[0, 6] = dx_da
        H_xyz_angle[0, 8] = dx_dr
        H_xyz_angle[1, 2] = 1.0
        H_xyz_angle[1, 6] = dy_da
        H_xyz_angle[1, 8] = dy_dr
        H_xyz_angle[2, 4] = 1.0
        H_xyz_angle[3, 6] = 1.0

        if use_extra:
            H_xyz_angle[0, 9] = dx_dr
            H_xyz_angle[1, 9] = dy_dr
            H_xyz_angle[2, 10] = 1.0

        # [x, y, z] -> [视线方位角, 视线俯仰角, 距离]
        one_plus_slope_sq = 1.0 + z * z / rho_sq

        H_ypd_xyz = np.array(
            [
                [
                    -y / rho_sq,
                    x / rho_sq,
                    0.0,
                ],
                [
                    -x * z / (one_plus_slope_sq * rho_sq * rho),
                    -y * z / (one_plus_slope_sq * rho_sq * rho),
                    1.0 / (one_plus_slope_sq * rho),
                ],
                [
                    x / distance,
                    y / distance,
                    z / distance,
                ],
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
        装甲板 yaw 方差随距离增大;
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

    @staticmethod
    def _measurement_from_pnp(result):
        """把一条 PnP 结果转换为四维观测, 装甲板 yaw 换算到外法线方向"""
        armor_xyz = np.asarray(
            result.T_armor2vehicle,
            dtype=np.float64,
        ).reshape(3)

        x, y, z = armor_xyz
        horizontal_sq = x * x + y * y
        horizontal = math.sqrt(max(horizontal_sq, 1e-12))
        distance = math.sqrt(max(horizontal_sq + z * z, 1e-12))

        return np.array(
            [
                math.atan2(y, x),
                math.atan2(z, horizontal),
                distance,
                _wrap_angle(float(result.yaw_armor2vehicle) + math.pi),
            ],
            dtype=np.float64,
        )

    def _predict(self, dt):
        """用匀速运动模型推进状态和协方差"""
        dt = min(max(float(dt), 0.0), MAX_PREDICT_DT)
        if dt <= 0.0:
            return

        F = np.eye(11, dtype=np.float64)
        F[0, 1] = dt
        F[2, 3] = dt
        F[4, 5] = dt
        F[6, 7] = dt

        a = dt ** 4 / 4.0
        b = dt ** 3 / 2.0
        c = dt ** 2

        Q = np.zeros((11, 11), dtype=np.float64)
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

    def _initialize(self, result):
        """用一帧 PnP 结果初始化整车状态"""
        armor_xyz = np.asarray(
            result.T_armor2vehicle,
            dtype=np.float64,
        ).reshape(3)
        radius = self.initial_radius
        angle = _wrap_angle(float(result.yaw_armor2vehicle) + math.pi)

        self.x = np.array(
            [
                armor_xyz[0] - radius * math.cos(angle),
                0.0,
                armor_xyz[1] - radius * math.sin(angle),
                0.0,
                armor_xyz[2],
                0.0,
                angle,
                0.0,
                radius,
                0.0,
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
        """按马氏距离选择装甲板编号, 超过门限返回 None"""
        best_id = None
        best_distance_sq = float("inf")

        for armor_id in range(self.armor_num):
            if armor_id in used_armor_ids:
                continue

            residual, H = self._residual(measurement, armor_id)
            S = H @ self.P @ H.T + noise

            try:
                distance_sq = float(
                    residual @ np.linalg.solve(S, residual)
                )
            except np.linalg.LinAlgError:
                continue

            if distance_sq < best_distance_sq:
                best_distance_sq = distance_sq
                best_id = armor_id

        if best_id is None or best_distance_sq > MATCH_GATE_CHI2:
            return None
        return best_id

    def _apply_update(self, measurement, noise, armor_id):
        """用一条测量更新状态"""
        residual, H = self._residual(measurement, armor_id)
        S = H @ self.P @ H.T + noise

        try:
            K = np.linalg.solve(S, H @ self.P).T
        except np.linalg.LinAlgError:
            return

        identity = np.eye(11, dtype=np.float64)
        self.x = self.x + K @ residual
        self.x[6] = _wrap_angle(self.x[6])

        I_KH = identity - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ noise @ K.T
        self.P = (self.P + self.P.T) * 0.5

    def _diverged(self):
        """状态或协方差已经不可信"""
        if not np.isfinite(self.x).all() or not np.isfinite(self.P).all():
            return True

        radius = self.x[8]
        if radius < RADIUS_MIN or radius > RADIUS_MAX:
            return True

        radius_other = radius + self.x[9]
        if radius_other < RADIUS_MIN or radius_other > RADIUS_MAX:
            return True

        if abs(self.x[7]) > OMEGA_MAX:
            return True

        return False

    def _result(self, timestamp, R_vehicle2gimbal):
        """把当前状态整理成炮管坐标系下的装甲板位姿"""
        angle = _wrap_angle(
            self.x[6] + self.last_armor_id * 2.0 * math.pi / self.armor_num
        )

        # 装甲板外法线绕 z 轴转到 angle, 再叠加固定的 15° 仰角
        R_armor2vehicle = _rotation_z(angle) @ _rotation_y(ARMOR_PITCH_RAD)
        T_armor2vehicle = self._armor_xyz(self.x, self.last_armor_id)

        return TrackResult(
            timestamp=float(timestamp),
            R_armor2gimbal=R_vehicle2gimbal @ R_armor2vehicle,
            T_armor2gimbal=(
                R_vehicle2gimbal @ (T_armor2vehicle - T_GIMBAL2VEHICLE)
            ).reshape(3),
            velocity=np.array(
                [self.x[1], self.x[3], self.x[5]],
                dtype=np.float64,
            ),
            omega=float(self.x[7]),
        )

    def update(self, timestamp, pnp_results, R_vehicle2gimbal):
        """
        输入该帧全部 PnP 结果与当前炮管姿态, 返回滤波后的目标位姿

        R_vehicle2gimbal 每帧由 IMU 姿态给出, 因为整车坐标系不旋转而炮管在旋转;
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

        remaining_results = list(pnp_results or [])
        used_armor_ids = set()

        if not self.initialized:
            if not remaining_results:
                return None

            # 用重投影误差最小的一条初始化
            first_result = min(
                remaining_results,
                key=lambda result: float(result.reprojection_error_px),
            )
            self._initialize(first_result)
            self.last_measurement_timestamp = timestamp
            used_armor_ids.add(self.last_armor_id)
            remaining_results = [
                result
                for result in remaining_results
                if result is not first_result
            ]

        # 逐块匹配: 每更新一块都用更新后的状态预测下一块
        for result in sorted(
            remaining_results,
            key=lambda item: float(item.reprojection_error_px),
        ):
            measurement = self._measurement_from_pnp(result)
            noise = self._measurement_noise(
                measurement,
                result.reprojection_error_px,
            )

            armor_id = self._match(measurement, noise, used_armor_ids)
            if armor_id is None:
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

        self.last_result = self._result(timestamp, R_vehicle2gimbal)
        return self.last_result
