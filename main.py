# -*- coding: utf-8 -*-
"""
装甲板视觉: 海康相机 -> YOLO -> 数字外接矩形 -> PnP -> EKF -> 画面

>> 调参看哪里
   import 下面第一个大区块就是「调参总入口」: 曝光、置信度、细化门限、PnP 验收、
   几何标定、EKF 噪声、学习开关全在那儿, 按"最可能影响识别与整车拟合"的顺序
   从 ① 排到 ⑩。改参数只改那一块, 其它文件不用动。

>> 一行跑起来
   from main import run
   run()

   或者直接
   python main.py

>> 也可以当库用, 以后接云台就调这个
   from main import ArmorVision
   vision = ArmorVision()
   result = vision.process(frame, timestamp)   # 返回滤完波的目标位姿
   print(result.matched_id, result.matcher)


1) 板间角度偏移 plate_da[i]  (PLATE_ANGLE_TRACKING)
   原来假设四块板严格差 90°, 真实车上的安装误差能让某块板偏好几度。
   这几度会全部压到整车朝向 θ 上 -> 每切一次板 θ 就跳一次, 角速度跟着尖峰。
   改法与 plate_dz 完全同构: 只在该板被看到时用角度残差慢慢学, 多块板时零均值。

2) 半径在线估计 (RADIUS_TRACKING)
   原来半径硬编码 0.30 m, 填错不会报错: 误差被车心完全吸收, 只表现为
   "对面两块板散开 2×半径差"。现在同一帧看到两块板时, 用它们之间的实测距离
   反推半径 (r = 距离 / (2·sin(夹角/2))), 夹角必须接近 90° 或 180° 才敢用。

合成真值对比(半径 0.285, 板角偏移 +0/+3/-2/+4 度, 高差 0/-4/+2/-1 cm):
   四块板位置最大偏差  39.8 mm -> 9.3 mm   (4.3 倍)
   车心 RMS 误差       16.6 mm -> 5.1 mm   (3.2 倍)
   学到的板角偏移与真值平均差 0.31 度
不想用就设 PLATE_ANGLE_TRACKING = False / RADIUS_TRACKING = False。

3) aim 输出带标准差
   aim = vision.process(...).aim 里多了 yaw_std_deg / pitch_std_deg / distance_std_m / trusted。
   这三个 std 是协方差投影到瞄准量上算出来的, 不是经验值:
   刚被测量纠正过就很小, 连着几帧没检测全靠预测就明显变大。
   云台可以据此决定跟紧还是保守, 或者暂时不开火 (门限 AIM_TRUST_DEG)。

=====================================================================
坐标系与角度约定
=====================================================================
相机: (右, 下, 前)            EKF: (前, 右, 下)
进 EKF 之前只是把分量换个顺序, 不发生旋转。
装甲板坐标系: x = 外法线, y = 横向(指向画面左), z = 纵向(指向画面下)
所以 EKF 里 z 向下为正: 目标在相机下方时 z > 0, 俯仰角算出来是"低头为正"。

=====================================================================
按键
=====================================================================
   1/2/3/4   强制只用一种二值化方法      0  回到自动选最优
   r         打开/关闭角点细化           d  显示二值化中间结果
   k         打开/关闭滤波(单独看识别)   q / ESC  退出
"""

import math
import os
import json
import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np

# TensorRT 8.5 的 python 绑定里写了 np.bool (numpy>=1.24 已删掉这个别名),
# 不补上加载 .engine 时会 AttributeError: module 'numpy' has no attribute 'bool'
if not hasattr(np, "bool"):
    np.bool = np.bool_

from armorDetect import armorDetector

# IMU 实时串口(可选)。接上云台后用于把相机系板子位姿补偿到整车系,
# 消除云台转动导致的「车心跟着转」假象。读不到串口时自动退化为纯相机系。
try:
    from imu_serial import ImuReceiver, quat_to_R
    _HAS_IMU = True
except ImportError:
    _HAS_IMU = False


#=============================================================================
#                          调 参 总 入 口
#  从上往下 = 越可能影响"识别效果 / 整车拟合"的越靠前, 出问题先查上面的。
#
#    ① 相机           曝光/增益/帧率/分辨率   —— 图像源, 错了后面全废
#    ② 检测           YOLO 置信度/输入尺寸     —— 漏检是"换板跳 11°"的头号原因
#    ③ 角点细化       二值化/轮廓/代价门限     —— 决定 PnP 的输入精度
#    ④ PnP 解算验收   枚举范围/重投影门限      —— 决定"这块板要不要"
#    ⑤ 几何标定       数字尺寸/半径/仰角/内参  —— 错了会系统性偏, 但不报错
#    ⑥ 观测噪声       EKF 信测量多少           —— 决定"跟得紧还是稳"
#    ⑦ 过程噪声门限   EKF 信自己多少           —— 决定"预测多远/何时丢"
#    ⑧ 慢变量学习     板间高差/角偏/半径       —— 自动标定, 一般不用动
#    ⑨ 瞄准输出       可信门限
#    ⑩ 显示
#
#  括号里的值就是当前默认值; 改完直接重跑 python main.py 即可
#=============================================================================


#────────────────────── ① 相机: 图像源, 错了后面全废 ──────────────────────
# 【曝光和帧率是互相约束的】一帧最长只能曝光 1/帧率 秒:
#   120 fps -> 最多 8333 us      60 fps -> 最多 16666 us
#   曝光设得比这个长, 相机就自己降帧率(实测 20000 us 时只剩 50 fps),
#   所以"120 fps"只是名义值, 启动时打印的实测帧率才是真的。
#
# 【曝光还决定运动拖影】拖影像素 ≈ 焦距(3136) × 角速度×曝光时间:
#   曝光 20000 us 时: 100度/秒 -> 55 px, 200度/秒 -> 110 px, 300度/秒 -> 165 px
#   曝光  8000 us 时: 100度/秒 -> 22 px, 200度/秒 -> 44 px, 300度/秒 -> 66 px
#   曝光  4000 us 时: 100度/秒 -> 11 px, 200度/秒 -> 22 px, 300度/秒 -> 33 px
# 拖影超过约 30 px 数字就糊成一片, YOLO 必然检不到 —— 这就是"高速转起来丢失"的主因。
# 想高速不丢, 曝光要压到 4000 以下; 但本机增益已到上限, 曝光一压画面就黑,
# 所以真正的解法是"加光/开大光圈", 不是继续调参数。
EXPOSURE_TIME_US = 11000.0

# 增益(dB)。只用来补亮度, 调大噪声同步变大(角点跟着抖)。
# 注意: 本机增益上限只有 16.98 dB, 设 16 已经基本到顶, 再没有余量了
GAIN_DB = 14.0

# Gamma: 小于 1 提亮暗部, 大于 1 压暗。默认 0.7。
# 实测: 继续往小调(0.5/0.35/0.2)画面确实变亮, 但数字与底板的对比度被压平,
# YOLO 置信度反而从 0.32 掉到 0.06 以下 —— 想让画面"看起来亮"可以调,
# 但想让识别更准, 不要调它, 去加光
CAMERA_GAMMA = 0.7

# 目标帧率。YOLO 跟不上时降到 60/90, 能少些取流排队, 但时间分辨率变差
TARGET_FPS = 30   # USB 链路 60fps 会溢出 -> endpoint halt/reset; 与 C++ 版一致限 30fps

# 分辨率。改了之后 CAMERA_MATRIX(内参) 必须重新标定, 否则距离全错
IMAGE_WIDTH = 1440
IMAGE_HEIGHT = 1080


#────────────────── ② 检测 ──────────────────
# 置信度阈值(0~1)。
DETECTION_CONFIDENCE = 0.05

# YOLO 推理输入尺寸。1440x1080 会被缩到这个尺寸再推理, 所以远处的小板子
# 只有十几像素。
# 实测同一张画面: 768 -> 置信度 0.319, 1024 -> 0.427, 1280 -> 0.382
# 代价: 640/768/960/1280 分别是 15/16/18/28 ms 每帧推理
DETECTION_IMAGE_SIZE = 768

# 每帧最多保留几个目标(按置信度取前 N)。想看四块板同时出框设 4(略慢)
DETECTION_MAX_TARGETS = 3

# 模型文件(与本文件同目录)。Jetson 上换成 TensorRT 引擎会快 2~3 倍:
#   改成 "best_fp16.engine" 即可, 其它代码不用动。
# 注意: .engine 与本机 GPU 架构绑定, 必须在目标机器上编译, 不能直接从台式机拷过去;
# 重建方法见 deploy/README.md
DETECTION_MODEL = "best_py_768.engine"


#──────────────── ③ 角点细化: 决定 PnP 的输入精度(米级误差来源) ──────────────
# ROI 按检测框尺寸自适应外扩: 距离远时框小, 固定像素会把整幅画面都包进来
ROI_MARGIN_RATIO = 0.35
ROI_MARGIN_MIN_PX = 10
ROI_MARGIN_MAX_PX = 80

# ROI 太小说明检测框本身就有问题, 不做细化                    (远处帧多可降到 16)
MIN_ROI_SIDE_PX = 24

# 每种二值化最多取几个轮廓参与评选                            (数字不是最大轮廓时提到 5~6)
CONTOURS_PER_METHOD = 3

# 轮廓面积下限(像素²), 再小就是噪点                           (远处帧多可降到 30)
MIN_CONTOUR_AREA_PX = 60.0

# 候选面积相对检测框面积的范围: 差太多说明抓到的不是框里的那个数字
# 收紧到 0.5~1.8 更抗误抓, 但远处更容易退回 YOLO 角点
AREA_RATIO_MIN = 0.25
AREA_RATIO_MAX = 2.50

# 候选中心相对检测框中心的偏移上限(占检测框对角线比例)         (收紧到 0.20 更抗误抓)
SHIFT_RATIO_MAX = 0.35

# 最短边 / 最长边 的下限: 数字斜着看时外接矩形会很扁, 但不能扁到退化成一条线
EDGE_RATIO_MIN = 0.10

# 代价 = 中心偏移 + 权重 * |ln(面积比)|, 越小越贴近检测框圈住的东西
COST_AREA_WEIGHT = 0.50

# 代价上限, 超过就认为整张 ROI 里没有像样的数字, 原样用 YOLO 的角点
# 收紧到 0.30~0.40 能减少抓错色块, 但远处会更常退回 YOLO 角点
MAX_COST = 0.70


#───────────────── ④ PnP 解算与验收: 决定"这块板要不要" ─────────────────
# 暴力枚举的搜索范围: 正对相机两侧各搜多少度, 以及步长
YAW_RANGE_DEG = 90.0
YAW_STEP_DEG = 1.0

# 重投影误差上限(像素), 拟合太差的解直接丢弃整块板
MEAN_REPROJECTION_ERROR_LIMIT_PX = 2.0
MAX_SINGLE_CORNER_ERROR_LIMIT_PX = 5.0

# 四边形在图像上的最小面积(像素²), 太小说明角点是乱的
MIN_QUAD_AREA_PX = 200.0


#─────────────── ⑤ 几何标定: 错了会系统性偏, 但不报错(最阴) ───────────────
# 板上那个"数字"的最小外接矩形实际宽高(米), 拿尺子量了填。
# PnP 全靠它把像素换成米: 填小了距离整体偏近, 填大了整体偏远, 是等比例缩放
DIGIT_WIDTH_M = 0.070
DIGIT_HEIGHT_M = 0.105

# 数字四角(米), 顺序必须是 order_corners 输出的 左上 -> 右上 -> 右下 -> 左下。
# 装甲板坐标系: x 外法线, y 指向画面左, z 指向画面下。
# 顺序错了(哪怕整体错开 180°)枚举出的解会全落在相机后面, 表现是"检到了但 PnP 没解"
OBJECT_POINTS = np.array(
    [
        [0.0, +DIGIT_WIDTH_M * 0.5, -DIGIT_HEIGHT_M * 0.5],
        [0.0, -DIGIT_WIDTH_M * 0.5, -DIGIT_HEIGHT_M * 0.5],
        [0.0, -DIGIT_WIDTH_M * 0.5, +DIGIT_HEIGHT_M * 0.5],
        [0.0, +DIGIT_WIDTH_M * 0.5, +DIGIT_HEIGHT_M * 0.5],
    ],
    dtype=np.float64,
)

# 装甲板数量与到整车旋转中心的水平半径(米)。
# 半径错了不会报错: 误差被车心完全吸收(差 6 cm 车心就偏 6 cm),
# 唯一的外在表现是"对面两块板散开 2×半径差"
ARMOR_NUM = 4
DEFAULT_ARMOR_RADIUS = 0.30

# 装甲板安装仰角(度)
ARMOR_PITCH_DEG = 15.0
ARMOR_PITCH_RAD = math.radians(ARMOR_PITCH_DEG)

# 相机内参(像素). 优先读 src/Camera 的标定 json(calibrate.py 产出), 读不到才用下面的副本.
# 为什么这样改: 原来这里是手抄的, json 更新了主程序也不会变, 两边悄悄不一致.
#
# 下面这份副本 = 2026-12-08 20:55 标定的结果(MV-CS016-10UC + 6mm 镜头, 22 视图,
# RMS 0.104 px, 已用 1 m 直尺独立验证 f 到 0.3%),
# **只是为了 json 丢失时程序还能启动**, 不是权威值. 权威值永远在 json 里.
_FALLBACK_CAMERA_MATRIX = np.array(
    [
        [1821.404415, 0.0, 711.703898],
        [0.0, 1819.110894, 589.697071],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
# 相机畸变系数
_FALLBACK_DISTORTION_COEFFS = np.array(
    [
        -0.058909,   # k1
        +0.221936,   # k2
        +0.004817,   # p1
        +0.000738,   # p2
        -0.531883,   # k3
    ],
    dtype=np.float64,
)


def _load_intrinsics():
    """
    读 src/Camera/distortionCoeffs_cameraMatrix_config.json

    返回 (K, D, 来源说明). 读不到/读坏了就退回兜底值, 并说明原因.
    顺带校验: json 里记的分辨率必须和 IMAGE_WIDTH/IMAGE_HEIGHT 一致,
    不一致的内参用起来会让所有距离系统性偏 —— 这种情况大声报出来.
    """
    import json
    import pathlib

    path = (pathlib.Path(__file__).resolve().parent
            / "src" / "Camera" / "distortionCoeffs_cameraMatrix_config.json")

    def _fallback(why):
        # 副本可能已经过期(换了相机/重标过), 所以要明确提示, 但不能让它挡住启动
        print("[内参] !!! 退回内置副本 (f=%.1f): %s"
              % (_FALLBACK_CAMERA_MATRIX[0, 0], why))
        print("[内参] !!! 内置副本可能已过期 —— 换过相机/重标过就会偏, "
              "请跑 src/Camera/calibrate.py 重新标定")
        return (_FALLBACK_CAMERA_MATRIX, _FALLBACK_DISTORTION_COEFFS,
                "内置副本(%s)" % why)

    if not path.is_file():
        return _fallback("没找到 %s" % path.name)
    try:
        with open(path, "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
        K = np.asarray(cfg["camera_matrix"], dtype=np.float64)
        D = np.asarray(cfg["distortion_coeffs"], dtype=np.float64)
        if K.shape != (3, 3) or D.size < 4:
            raise ValueError("矩阵尺寸不对")
    except Exception as exc:
        return _fallback("读 json 失败: %s" % exc)

    size = cfg.get("image_size")
    if size and list(size) != [IMAGE_WIDTH, IMAGE_HEIGHT]:
        print("[内参] 警告: json 是在 %s 下标定的, 而当前跑的是 %dx%d —— "
              "所有距离都会系统性偏, 请重标或改分辨率"
              % (list(size), IMAGE_WIDTH, IMAGE_HEIGHT))
    rms = cfg.get("rms_px")
    src = "json(%s" % path.name
    if rms is not None:
        src += ", RMS %.3f px" % float(rms)
    if size:
        src += ", %dx%d" % (size[0], size[1])
    return K, D, src + ")"


CAMERA_MATRIX, DISTORTION_COEFFS, INTRINSICS_SOURCE = _load_intrinsics()

# 内参的逆, DLT 求解平移时要用
INVERSE_CAMERA_MATRIX = np.linalg.inv(CAMERA_MATRIX)


#──────────────────── ⑤.5 IMU 云台补偿(可选) ────────────────────
# IMU 固定在云台上, 与炮口同轴同向(只有轴向几厘米平移, 可忽略)。
# 四元数 q = R_chip2ref(芯片随云台转 -> 上电自拟参考系, 两者都是 +Z 竖直向上)。
# 用它把 PnP 解出的「相机系」板子位姿补偿到静止参考系, 消除云台转动。
#
# 坐标系:
#   相机系(OpenCV): +x右  +y下  +z前(光轴)
#   IMU chip 系   : +z上, x/y 在水平面(芯片贴装朝向)
#   IMU ref  系   : +z上, 上电自拟水平朝向
#   整车/炮口系   : 静止, 炮口指向为前
#
# 相机与 IMU 芯片之间的手眼外参由标定文件提供, 不使用名义轴映射代替实测值。
USE_IMU_COMPENSATION = True      # 是否启用 IMU 云台转动补偿

# ── 调试开关: 是否往主控发角度帧(视觉->主控 15 字节命令) ──
# 默认开。设环境变量 VISION_TX=0 可临时关闭(只收不发)。
# 关掉时检测/追踪/EKF 照常, 只是不发串口命令, 用于排查 TX 是否影响 IMU 接收。
SERIAL_TX_ENABLED = os.environ.get("VISION_TX", "1") != "0"
IMU_FRESH_MAX_AGE_S = 0.1        # 姿态过期时暂停观测和投影, 不切换滤波坐标系

# p_chip = R_CAM2CHIP @ p_camera_cv + T_CAM2CHIP; translation is meters.
CAMERA_IMU_EXTRINSIC_PATH = (
    Path(__file__).resolve().parent / "src" / "Camera" / "camera_imu_extrinsic.json"
)


def _load_camera_imu_extrinsic(path=CAMERA_IMU_EXTRINSIC_PATH):
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing camera-IMU hand-eye calibration: {path}. "
            "Run src/Camera/calibrate_camera_imu.py first."
        )
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if cfg.get("calibrated") is not True:
        raise ValueError(f"Extrinsic calibration is not marked calibrated: {path}")
    rotation = np.asarray(cfg["R_camera_to_gimbal"], dtype=np.float64)
    translation = np.asarray(cfg["t_camera_to_gimbal_m"], dtype=np.float64).reshape(-1)
    if rotation.shape != (3, 3) or translation.shape != (3,):
        raise ValueError("Extrinsic rotation/translation must be 3x3 and length 3")
    if (not np.isfinite(rotation).all() or not np.isfinite(translation).all()
            or abs(np.linalg.det(rotation) - 1.0) > 1e-3
            or np.linalg.norm(rotation.T @ rotation - np.eye(3)) > 1e-3):
        raise ValueError("Extrinsic file contains an invalid rigid transform")
    print("[外参] 已加载 %s | t=%s m" % (path.name, np.round(translation, 4)))
    return rotation, translation


R_CAM2CHIP, T_CAM2CHIP = _load_camera_imu_extrinsic()


def _cam2chip(p):
    """Transform a point/vector in OpenCV camera axes into IMU chip axes."""
    return R_CAM2CHIP @ np.asarray(p, dtype=np.float64) + T_CAM2CHIP


def imu_transform_to_ref(q):
    """Return camera-local EKF -> static reference EKF rigid transform."""
    camera_cv_from_local = np.array(
        [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    local_from_chip = np.diag([1.0, -1.0, -1.0])
    chip_to_ref = quat_to_R(q)
    rotation = local_from_chip @ chip_to_ref @ R_CAM2CHIP @ camera_cv_from_local
    translation = local_from_chip @ chip_to_ref @ T_CAM2CHIP
    return rotation, translation


def imu_rotation_to_ref(q):
    """Compatibility helper for callers needing only the rotational part."""
    return imu_transform_to_ref(q)[0]


def _quat_yaw_deg(q):
    """从四元数 R_chip2ref 提取「绕参考系竖直轴(+z)的偏航角」(度)。

    yaw 角 = chip 的 +x(前)方向在 ref 水平面(xy)内的朝向角。
    等价于把 R 的 +x 列向量取 atan2(y, x)。
    """
    R = quat_to_R(q)
    # R 的第 0 列 = chip 的 +x 轴在 ref 系下的方向
    return math.degrees(math.atan2(R[1, 0], R[0, 0]))


def compensate_detection_to_ref(detection, q, normal_local=None):
    """把 build_detection 的返回 (ekf_pos, yaw, err) 补偿到静止参考系。

    位置和完整法线使用同一旋转。旧三元组接口没有法线时按固定安装倾角恢复,
    主流程由 build_detection 直接旋转完整 PnP 结果, 不经过此近似接口。
    """
    ekf_pos, yaw, err = detection
    rotation, offset = imu_transform_to_ref(q)
    if normal_local is None:
        # 三元组旧接口没有完整法线, 只能按安装倾角恢复; 主流程直接旋转 PnP 结果。
        normal_local = (_rotation_z(yaw) @ _rotation_y(ARMOR_PITCH_RAD))[:, 0]
    normal_ref = rotation @ normal_local
    yaw_ref = _wrap_angle(math.atan2(normal_ref[1], normal_ref[0]))
    return rotation @ ekf_pos + offset, yaw_ref, err


#────────────────── ⑥ 观测噪声: 决定 EKF "信测量"多少 ──────────────────
# 测量 = [视线方位角, 视线俯仰角, 距离, 装甲板法线角], 下面是它们的基础方差。
# 方差给小 = 更信测量(跟得紧, 但噪声会进来); 给小大 = 更信预测(稳, 但滞后)。
#
# 装甲板法线角是"整车朝向 θ"的唯一观测来源(方位/距离对 θ 无信息),
# 所以这一项最关键: 给太大, 静止目标上 θ 会自己漂, 模型整体歪向一边
BEARING_VAR_BASE = 4.0e-3
DISTANCE_VAR_BASE = 4.0e-2
ARMOR_YAW_VAR_BASE = 5.0e-2

# 距离方差随观测角变差: 正对时投影面积最大, 侧对时只剩一条边(除以 cos²)
MIN_FACE_SQ = 0.02

# 装甲板角度方差随距离线性增大
ARMOR_YAW_VAR_PER_METER = 2.0e-2

# 重投影误差的放大尺度(像素), 拟合越差越不可信
REPROJECTION_ERROR_SCALE_PX = 2.0


#────────────── ⑦ 过程噪声与门限: 决定 EKF "信自己"多少 ──────────────
# 初始状态协方差, 状态顺序:
# [中心x, vx, 中心y, vy, 中心z, vz, 角度, 角速度]
# 位置方差给大(1.0)首帧收敛慢但不会锁死错解; 给小收敛快但可能锁在错解上
INITIAL_COVARIANCE = np.diag(
    [
        1.0,    # 中心 x
        64.0,   # 中心 vx
        1.0,    # 中心 y
        64.0,   # 中心 vy
        0.25,   # 中心 z
        4.0,    # 中心 vz
        0.4,    # 角度
        110.0,  # 角速度
    ]
).astype(np.float64)

# 水平方向的加速度过程噪声(越大越敢机动, 也越容易抖)
PROCESS_ACCEL_VAR = 100.0
# 角加速度过程噪声。注意: 这个不能单独降低, 降了静止更稳但真转动时跟不上
PROCESS_ANGULAR_ACCEL_VAR = 400.0

# 竖直方向的过程噪声: 地面上的车高度几乎不变, 给大了 z 就会自己漂
PROCESS_ACCEL_VAR_Z = 4.0

# 竖直速度的一阶惯性时间常数(秒), 越小越"记得住"当前高度, 抗抖动越强
VERTICAL_VELOCITY_TIME_CONSTANT_S = 0.25

# 单步预测的最大时长(秒), 超过这个间隔就不再相信匀速模型
MAX_PREDICT_DT = 0.1

# 连续无有效检测超过该时长即认为目标丢失, 直接 reset
LOST_TIMEOUT_S = 0.3

# 马氏距离门限, 超过即认为该检测不属于当前目标(建议先算一遍 d² 分布再动)
MATCH_GATE_CHI2 = 15.0

# 发散判据: 角速度超过这个值(弧度/秒)就 reset
OMEGA_MAX = 40.0


#──────────── ⑧ 慢变量学习: 自动标定, 一般不用动 ────────────
# 板间高度差: 相邻板不一样高时, 让每块板学一个自己的竖直偏移,
# 否则模型会跟着当前匹配到的那块板整体上下抽
PLATE_HEIGHT_TRACKING = True
# 学习速率: 每看到该板一次吃掉残差的这个比例, 0.05~0.12 合适
PLATE_HEIGHT_LEARN_RATE = 0.10
# 板间高差的物理上限(米), 超过当异常不采纳
PLATE_HEIGHT_LIMIT_M = 0.35

# 板间角度偏移: 四块板不可能正好差 90°, 让每块板学自己的角度偏移,
# 否则这几度会全压到整车朝向 θ 上, 每切一次板 θ 就跳一次
PLATE_ANGLE_TRACKING = True
PLATE_ANGLE_LEARN_RATE = 0.08
# 角度偏移的物理上限(度)
PLATE_ANGLE_LIMIT_DEG = 12.0

# 半径在线估计: 同一帧看到两块板时用实测距离反推半径
# (r = 距离 / (2·sin(夹角/2)), 夹角必须接近 90° 或 180° 才敢用)
RADIUS_TRACKING = True
RADIUS_LEARN_RATE = 0.02
RADIUS_LIMIT_MIN_M = 0.15
RADIUS_LIMIT_MAX_M = 0.45
RADIUS_PAIR_TOLERANCE_DEG = 25.0


#────────────────────────── ⑨ 瞄准输出 ──────────────────────────
# 可信门限(度): 协方差投影出的 yaw/pitch 标准差都小于它, aim["trusted"] 才为 True。
# 注意 std 的绝对值偏保守(因为 R 标得偏松), 用法是"看它有没有涨",
# 不是"说 1 度就真准到 1 度"。实测: 稳定跟踪约 1.6°, 漏检 100 ms 涨到 3.1°
AIM_TRUST_DEG = 3.0


#─────────────────────────── ⑩ 显示 ───────────────────────────
WINDOW_NAME = "armor vision"
DISPLAY_WIDTH = 960
DISPLAY_HEIGHT = 720

HUD_FONT_SCALE = 0.55

# 调试面板里每种二值化的缩略图尺寸
PANEL_TILE_WIDTH = 150
PANEL_TILE_HEIGHT = 110

METHOD_NAMES = ("adaptive", "otsu_inv", "otsu", "canny")
#=============================================================================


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

    def __init__(self, matched_id, plates, plate_z, plate_sigma=None):
        # 当前实际匹配上的装甲板编号
        self.matched_id = matched_id
        # 四块装甲板的 (R_armor2ekf, T_armor2ekf), 下标就是装甲板编号
        self.plates = plates
        # 四块装甲板各自的竖直坐标(EKF 系, 向下为正), 用来观察板间高差
        self.plate_z = plate_z
        # 每块板的瞄准量标准差: (方位角rad, 抬头角rad, 水平距离m)
        # 由滤波器协方差投影得到, 不是经验值。预测越久没人纠正, 这三个数越大
        self.plate_sigma = plate_sigma
        self.rotation_to_ref = None
        self.plate_position_covariance = None

    @property
    def matched_plate(self):
        """当前匹配到的装甲板 (R, T)"""
        return self.plates[self.matched_id]

    @property
    def matched_sigma(self):
        """当前匹配板的 (方位角rad, 抬头角rad, 水平距离m) 标准差"""
        if self.plate_sigma is None:
            return None
        return self.plate_sigma[self.matched_id]


class ArmorTracker:
    """
    整车扩展卡尔曼滤波器

    状态 8 维: [cx, vx, cy, vy, cz, vz, 角度, 角速度]
    cz 是"整车高度基准", 每块板真正的高度是 cz + plate_dz[板号],
    plate_dz 不是 Filter 状态(它是慢变量, 用残差在线学), 见 _learn_plate_height
    """

    def __init__(self, armor_radius=DEFAULT_ARMOR_RADIUS, armor_num=ARMOR_NUM):
        self.armor_num = armor_num
        # 半径是常量参数, 不进状态
        # 它和装甲板沿法线方向的位置是退化的, 放进状态会被相机运动带着跑
        self.radius = float(armor_radius)

        # 状态顺序: [cx, vx, cy, vy, cz, vz, 角度, 角速度]
        self.x = np.zeros(8, dtype=np.float64)
        self.P = np.eye(8, dtype=np.float64)

        # 每块板的竖直偏移(米), 下标就是装甲板编号
        self.plate_dz = np.zeros(armor_num, dtype=np.float64)
        # 哪几块板真正被看到过: 只有见过的板才参与零均值解耦
        self.plate_seen = np.zeros(armor_num, dtype=bool)

        # 每块板相对"严格 90°"的角度偏移(弧度), 同样是慢变量, 用残差在线学
        self.plate_da = np.zeros(armor_num, dtype=np.float64)
        self.plate_angle_seen = np.zeros(armor_num, dtype=bool)

        self.initialized = False
        self.last_timestamp = None
        self.last_measurement_timestamp = None
        self.last_armor_id = 0
        self.last_result = None

    def reset(self):
        """丢弃全部状态, 回到未初始化"""
        self.x = np.zeros(8, dtype=np.float64)
        self.P = np.eye(8, dtype=np.float64)
        self.plate_dz = np.zeros(self.armor_num, dtype=np.float64)
        self.plate_seen = np.zeros(self.armor_num, dtype=bool)
        self.plate_da = np.zeros(self.armor_num, dtype=np.float64)
        self.plate_angle_seen = np.zeros(self.armor_num, dtype=bool)
        self.initialized = False
        self.last_timestamp = None
        self.last_measurement_timestamp = None
        self.last_armor_id = 0
        self.last_result = None

    def _armor_angle(self, state, armor_id):
        """
        装甲板外法线在水平面内的方向角

        严格 90° 假设 + 这块板自己学到的安装角偏移。偏移和 dz 一样是慢变量,
        不进状态, 所以输出对 θ 的雅可比仍然是 1, 其余推导不用改
        """
        return _wrap_angle(
            state[6]
            + armor_id * 2.0 * math.pi / self.armor_num
            + self.plate_da[armor_id]
        )

    def _armor_z(self, state, armor_id):
        """
        指定装甲板的竖直坐标

        整车高度基准 + 这块板自己的高差。这就是修复"整体上下抽"的那一行:
        原来四块板直接共用 state[4], 现在每块板带自己的 plate_dz
        """
        return state[4] + self.plate_dz[armor_id]

    def _armor_position(self, state, armor_id):
        """根据整车状态计算指定装甲板的位置"""
        angle = self._armor_angle(state, armor_id)

        # 装甲板 x 轴是外法线, 所以装甲板位置 = 中心 + 半径 * 外法线
        return np.array(
            [
                state[0] + self.radius * math.cos(angle),
                state[2] + self.radius * math.sin(angle),
                self._armor_z(state, armor_id),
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
        # 注意 H[2, 4] 恒为 1: 板高对"整车高度基准"的导数不受 plate_dz 影响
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

    def _aim_jacobian(self, state, armor_id):
        """
        瞄准量对 8 维状态的雅可比

        瞄准量是 [方位角(右转为正), 抬头角(抬头为正), 水平距离],
        和测量里的 [方位角, 俯仰角, 距离] 只差两个符号 + 距离取水平投影:
          pitch_aim = atan2(-z, 水平) = -俯仰角
          distance  = 水平距离, 不是三维距离
        """
        angle = self._armor_angle(state, armor_id)
        sin_angle = math.sin(angle)
        cos_angle = math.cos(angle)

        x, y, z = self._armor_position(state, armor_id)
        rho_sq = max(x * x + y * y, 1e-12)
        rho = math.sqrt(rho_sq)
        one_plus_slope_sq = 1.0 + z * z / rho_sq

        dx_da = -self.radius * sin_angle
        dy_da = self.radius * cos_angle

        # 装甲板 [x, y, z, 角度] 对状态的偏导
        j_xyz_angle = np.zeros((4, 8), dtype=np.float64)
        j_xyz_angle[0, 0] = 1.0
        j_xyz_angle[0, 6] = dx_da
        j_xyz_angle[1, 2] = 1.0
        j_xyz_angle[1, 6] = dy_da
        j_xyz_angle[2, 4] = 1.0
        j_xyz_angle[3, 6] = 1.0

        # [x, y, z] -> [方位角, 抬头角, 水平距离]
        j_aim_xyz = np.array(
            [
                [-y / rho_sq, x / rho_sq, 0.0],
                [
                    x * z / (one_plus_slope_sq * rho_sq * rho),
                    y * z / (one_plus_slope_sq * rho_sq * rho),
                    -1.0 / (one_plus_slope_sq * rho),
                ],
                [x / rho, y / rho, 0.0],
            ],
            dtype=np.float64,
        )

        return j_aim_xyz @ j_xyz_angle[:3, :]

    def _aim_sigma(self, state, armor_id):
        """
        把协方差投影到瞄准量上, 返回 (方位角std, 抬头角std, 水平距离std)

        这就是"靶子周围的圈有多大": 刚用测量校正完, 圈很小;
        连着几帧没人纠正, 圈就随着预测一步步涨大
        """
        jacobian = self._aim_jacobian(state, armor_id)
        covariance = jacobian @ self.P @ jacobian.T
        return tuple(
            math.sqrt(max(float(covariance[i, i]), 0.0)) for i in range(3)
        )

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
        """
        用匀速运动模型推进状态和协方差

        竖直方向单独处理: 过程噪声更小, 竖直速度还带一阶惯性衰减,
        这样即使残留一点点高度冲突, 也只会在 z 上留一个很小的台阶, 不会来回抽
        """
        dt = min(max(float(dt), 0.0), MAX_PREDICT_DT)
        if dt <= 0.0:
            return

        # 竖直速度的衰减系数, 1.0 表示完全不衰减(旧行为)
        if VERTICAL_VELOCITY_TIME_CONSTANT_S > 0.0:
            decay = math.exp(-dt / VERTICAL_VELOCITY_TIME_CONSTANT_S)
        else:
            decay = 1.0

        F = np.eye(8, dtype=np.float64)
        F[0, 1] = dt
        F[2, 3] = dt
        # 位置增量用衰减前后速度的均值, 和 F[5, 5] 的衰减自洽
        F[4, 5] = dt * 0.5 * (1.0 + decay)
        F[5, 5] = decay
        F[6, 7] = dt

        a = dt ** 4 / 4.0
        b = dt ** 3 / 2.0
        c = dt ** 2

        Q = np.zeros((8, 8), dtype=np.float64)
        for position_index, velocity_index, accel_var in (
            (0, 1, PROCESS_ACCEL_VAR),
            (2, 3, PROCESS_ACCEL_VAR),
            (4, 5, PROCESS_ACCEL_VAR_Z),
        ):
            Q[position_index, position_index] = a * accel_var
            Q[position_index, velocity_index] = b * accel_var
            Q[velocity_index, position_index] = b * accel_var
            Q[velocity_index, velocity_index] = c * accel_var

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

        # 首帧看到的那块当作 0 号板, 它的高差先按 0 处理, 基准高度直接取它的 z
        self.plate_dz = np.zeros(self.armor_num, dtype=np.float64)
        self.plate_seen = np.zeros(self.armor_num, dtype=bool)
        self.plate_seen[0] = True

        # 角度偏移同理, 首帧这块当作基准, 偏移为 0
        self.plate_da = np.zeros(self.armor_num, dtype=np.float64)
        self.plate_angle_seen = np.zeros(self.armor_num, dtype=bool)
        self.plate_angle_seen[0] = True

        self.initialized = True
        self.last_armor_id = 0

    def _learn_plate_height(self, armor_id, z_measured):
        """
        学第 armor_id 块板相对"整车高度基准"的竖直偏移

        只看到一块板时不做任何事(没有相邻板就没有高差可言, 全部交给 state[4]);
        看到两块以上时把 plate_dz 零均值化: 平均值属于整车高度(归 state[4]),
        plate_dz 只保留板与板之间的相对差

        这样无论当前匹配到哪块板, 模型都能自己摆对高度, 不会整体上下抽
        """
        if not PLATE_HEIGHT_TRACKING:
            return

        residual = z_measured - self._armor_z(self.x, armor_id)
        self.plate_dz[armor_id] += PLATE_HEIGHT_LEARN_RATE * residual
        self.plate_seen[armor_id] = True

        if int(self.plate_seen.sum()) >= 2:
            self.plate_dz[self.plate_seen] -= float(
                self.plate_dz[self.plate_seen].mean()
            )
        else:
            self.plate_dz[armor_id] = 0.0

        np.clip(
            self.plate_dz,
            -PLATE_HEIGHT_LIMIT_M,
            PLATE_HEIGHT_LIMIT_M,
            out=self.plate_dz,
        )

    def _learn_plate_angle(self, armor_id, yaw_measured):
        """
        学第 armor_id 块板相对"严格 90°"的安装角偏移

        和 _learn_plate_height 完全同构: 先把残差喂给这块板自己的偏移,
        整车朝向 θ 只吃平均值, 于是切板时 θ 不再跟着跳

        只看到一块板时偏移归零(没有另一块板就没有"相对差"可言)
        """
        if not PLATE_ANGLE_TRACKING:
            return

        residual = _wrap_angle(yaw_measured - self._armor_angle(self.x, armor_id))
        self.plate_da[armor_id] += PLATE_ANGLE_LEARN_RATE * residual
        self.plate_angle_seen[armor_id] = True

        if int(self.plate_angle_seen.sum()) >= 2:
            self.plate_da[self.plate_angle_seen] -= float(
                self.plate_da[self.plate_angle_seen].mean()
            )
        else:
            self.plate_da[armor_id] = 0.0

        limit = math.radians(PLATE_ANGLE_LIMIT_DEG)
        np.clip(self.plate_da, -limit, limit, out=self.plate_da)

    def _learn_radius(self, matched):
        """
        用同一帧看到的两块板反推半径

        两块板夹角 delta 时, 它们之间的真实距离应该是 2r·sin(delta/2),
        反过来量到的距离除回去就是 r 的估计。只有夹角接近 90° 或 180° 时才敢用,
        否则说明编号匹配本身就错了, 拿它算半径会把 r 带跑

        radius 是常量时这一项退化: 填错的半径没法被观测纠正, 只能靠这里在线量
        """
        if not RADIUS_TRACKING or len(matched) < 2:
            return

        estimates = []
        for first in range(len(matched)):
            for second in range(first + 1, len(matched)):
                _, position_a, yaw_a = matched[first]
                _, position_b, yaw_b = matched[second]

                delta = abs(_wrap_angle(yaw_b - yaw_a))
                spread = 2.0 * math.sin(delta * 0.5)
                # 两块板几乎同向时, 距离对半径几乎没有区分度, 跳过
                if spread < 0.3:
                    continue

                tolerance = math.radians(RADIUS_PAIR_TOLERANCE_DEG)
                if (
                    abs(delta - math.pi * 0.5) > tolerance
                    and abs(delta - math.pi) > tolerance
                ):
                    continue

                estimates.append(
                    float(np.linalg.norm((position_a - position_b)[:2])) / spread
                )

        if not estimates:
            return

        estimate = float(np.mean(estimates))
        if not RADIUS_LIMIT_MIN_M <= estimate <= RADIUS_LIMIT_MAX_M:
            return

        self.radius += RADIUS_LEARN_RATE * (estimate - self.radius)
        self.radius = min(
            max(self.radius, RADIUS_LIMIT_MIN_M), RADIUS_LIMIT_MAX_M
        )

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
        plate_z = []
        plate_sigma = []
        for armor_id in range(self.armor_num):
            # 装甲板外法线绕 z 轴转到 angle, 再叠加固定的安装仰角
            plates.append(
                (
                    _rotation_z(self._armor_angle(self.x, armor_id))
                    @ _rotation_y(ARMOR_PITCH_RAD),
                    self._armor_position(self.x, armor_id),
                )
            )
            plate_z.append(self._armor_z(self.x, armor_id))
            plate_sigma.append(self._aim_sigma(self.x, armor_id))
        result = TrackResult(
            self.last_armor_id,
            plates,
            np.array(plate_z),
            plate_sigma,
        )
        result.plate_position_covariance = []
        for armor_id in range(self.armor_num):
            angle = self._armor_angle(self.x, armor_id)
            jacobian = np.zeros((3, 8), dtype=np.float64)
            jacobian[0, 0] = jacobian[1, 2] = jacobian[2, 4] = 1.0
            jacobian[0, 6] = -self.radius * math.sin(angle)
            jacobian[1, 6] = self.radius * math.cos(angle)
            result.plate_position_covariance.append(jacobian @ self.P @ jacobian.T)
        return result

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
        matched = []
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

            # 先学这块板自己的高差和角度偏移, 再更新滤波器:
            # 这两个慢变量先吃掉残差, 整车的高度基准和朝向就不会被这块板拽着走
            self._learn_plate_height(armor_id, position[2])
            self._learn_plate_angle(armor_id, yaw)

            self._apply_update(measurement, noise, armor_id)
            used_armor_ids.add(armor_id)
            self.last_armor_id = armor_id
            self.last_measurement_timestamp = timestamp
            # 留给 _learn_radius: 同一帧的两块板之间能反推整车半径
            matched.append((armor_id, position, yaw))

            if self._diverged():
                self.reset()
                return None

        self._learn_radius(matched)

        if self.last_measurement_timestamp is not None:
            if timestamp - self.last_measurement_timestamp > LOST_TIMEOUT_S:
                self.reset()
                return None

        if not self.initialized:
            return None

        self.last_result = self._result()
        return self.last_result


def aim_from_result(track_result, armor_id=None):
    """
    把滤波结果转成云台要的两个角(度)、距离(米), 以及它们各自的标准差

    yaw   方位角, 右转为正
    pitch 抬头的角度, 抬头为正(已经按"低头为正"的 z 约定做了取反)
    distance 水平距离

    *_std 来自滤波器协方差投影, 不是经验值:
      刚被测量纠正过 -> 很小; 连着几帧没检测、全靠预测 -> 明显变大。
      云台可以据此决定"跟紧一点"还是"保守一点", 或者暂时不开火。

    这就是接云台时唯一要取的东西
    """
    if track_result is None:
        return None

    if armor_id is None:
        armor_id = track_result.matched_id

    R_armor2ekf, T_armor2ekf = track_result.plates[armor_id]
    rotation_to_ref = track_result.rotation_to_ref
    if rotation_to_ref is not None:
        # Camera-relative angles must not be calculated from reference positions.
        translation_to_ref = (np.zeros(3) if track_result.translation_to_ref is None
                              else track_result.translation_to_ref)
        T_armor2ekf = rotation_to_ref.T @ (T_armor2ekf - translation_to_ref)
    x, y, z = T_armor2ekf

    horizontal = math.hypot(x, y)
    aim = {
        "yaw_deg": math.degrees(math.atan2(y, x)),
        "pitch_deg": math.degrees(math.atan2(-z, max(horizontal, 1e-6))),
        "distance_m": horizontal,
        "armor_id": armor_id,
    }

    sigma = track_result.plate_sigma
    if rotation_to_ref is not None:
        if track_result.plate_position_covariance is None:
            sigma = None
        else:
            covariance = track_result.plate_position_covariance[armor_id]
            covariance = rotation_to_ref.T @ covariance @ rotation_to_ref
            rho_sq = max(x * x + y * y, 1e-12)
            rho = math.sqrt(rho_sq)
            distance_sq = max(rho_sq + z * z, 1e-12)
            jacobian = np.array([
                [-y / rho_sq, x / rho_sq, 0.0],
                [x*z / (rho*distance_sq), y*z / (rho*distance_sq), -rho / distance_sq],
                [x / rho, y / rho, 0.0],
            ])
            aim_covariance = jacobian @ covariance @ jacobian.T
            sigma = list(sigma) if sigma is not None else [None] * len(track_result.plates)
            sigma[armor_id] = tuple(np.sqrt(np.maximum(np.diag(aim_covariance), 0.0)))
    if sigma is not None:
        yaw_std, pitch_std, distance_std = sigma[armor_id]
        aim["yaw_std_deg"] = math.degrees(yaw_std)
        aim["pitch_std_deg"] = math.degrees(pitch_std)
        aim["distance_std_m"] = distance_std
        # 两个角都够准时才认为"敢打", 门限见 AIM_TRUST_DEG
        aim["trusted"] = (
            aim["yaw_std_deg"] <= AIM_TRUST_DEG
            and aim["pitch_std_deg"] <= AIM_TRUST_DEG
        )
    else:
        aim["yaw_std_deg"] = None
        aim["pitch_std_deg"] = None
        aim["distance_std_m"] = None
        aim["trusted"] = None

    return aim


def angle_delta_from_imu_reference(track_result, imu_quaternion, armor_id=None):
    """Return target yaw/pitch errors relative to the current IMU attitude.

    Target coordinates are in the IMU startup reference frame; output is a
    shortest-path yaw increment and an up-positive pitch increment, in radians.
    """
    if track_result is None or imu_quaternion is None:
        return None
    if armor_id is None:
        armor_id = track_result.matched_id
    target = np.asarray(track_result.plates[armor_id][1], dtype=np.float64)
    if target.shape != (3,) or not np.isfinite(target).all():
        return None

    target_yaw = math.atan2(target[1], target[0])
    target_pitch = math.atan2(-target[2], max(math.hypot(target[0], target[1]), 1e-9))

    # IMU q maps chip axes into its startup reference. Convert chip +X forward
    # into the project's reference EKF axes (forward, right, down).
    rotation = quat_to_R(imu_quaternion)
    forward = np.array([rotation[0, 0], -rotation[1, 0], -rotation[2, 0]])
    current_yaw = math.atan2(forward[1], forward[0])
    current_pitch = math.atan2(
        -forward[2], max(math.hypot(forward[0], forward[1]), 1e-9)
    )
    yaw_delta = _wrap_angle(target_yaw - current_yaw)
    pitch_delta = target_pitch - current_pitch
    return yaw_delta, pitch_delta


#────────────────────────── 开火裁决(电平语义) ──────────────────────────
# fire=0x01 表示「目标已锁定 + 允许射击」, 是一个持续电平, 不是单次点射脉冲。
# 开火条件(保守):
#   ① 瞄准协方差收敛(aim["trusted"]): yaw/pitch 标准差都 ≤ AIM_TRUST_DEG
#   ② 云台已基本对准: |yaw_delta| 与 |pitch_delta| 都 ≤ FIRE_ANGLE_DEG
#   ③ 距离在弹道有效区间 [FIRE_DIST_MIN_M, FIRE_DIST_MAX_M] 内
#   ④ 连续 FIRE_DEBOUNCE_ON 帧都满足才置 1(去抖, 防单帧噪声误触发)
#   ⑤ 连续 FIRE_DEBOUNCE_OFF 帧不满足才拉回 0(滞后, 防反复抖动)
FIRE_ANGLE_DEG = 2.0        # 云台对准误差门限(度)
FIRE_DIST_MIN_M = 0.5       # 最近有效距离(米)
FIRE_DIST_MAX_M = 6.0       # 最远有效距离(米)
FIRE_DEBOUNCE_ON = 8        # 连续满足多少帧才开火(~130ms @60fps)
FIRE_DEBOUNCE_OFF = 6       # 连续不满足多少帧才停火


class FireArbiter:
    """开火裁决器: 把逐帧的「能否开火」布尔值去抖成一个稳定的 fire 电平。"""

    def __init__(self):
        self._on_count = 0
        self._off_count = 0
        self.state = False

    def update(self, should_fire):
        """输入本帧是否满足开火条件, 返回去抖后的 fire 电平。"""
        if should_fire:
            self._on_count += 1
            self._off_count = 0
        else:
            self._off_count += 1
            self._on_count = 0

        if not self.state and self._on_count >= FIRE_DEBOUNCE_ON:
            self.state = True
        elif self.state and self._off_count >= FIRE_DEBOUNCE_OFF:
            self.state = False
        return self.state

    def reset(self):
        self._on_count = 0
        self._off_count = 0
        self.state = False


def fire_decision(aim, yaw_delta, pitch_delta):
    """逐帧判断「此刻是否满足开火条件」。返回 bool。

    aim 为 None(无目标/无协方差)时直接 False; 其余按上面 ①~③ 逐条判定。
    """
    if aim is None or aim.get("trusted") is not True:
        return False
    dist = aim.get("distance_m")
    if dist is None or not (FIRE_DIST_MIN_M <= dist <= FIRE_DIST_MAX_M):
        return False
    if abs(math.degrees(yaw_delta)) > FIRE_ANGLE_DEG:
        return False
    if abs(math.degrees(pitch_delta)) > FIRE_ANGLE_DEG:
        return False
    return True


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


def build_detection(corners, rotation_to_ref=None, translation_to_ref=None):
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
    position = to_ekf_axis(T_armor2camera)
    if rotation_to_ref is not None:
        # Transform the full PnP normal, including pitch and roll, with position.
        R_armor2ekf = rotation_to_ref @ R_armor2ekf
        offset = (np.zeros(3, dtype=np.float64) if translation_to_ref is None
                  else np.asarray(translation_to_ref, dtype=np.float64))
        position = rotation_to_ref @ position + offset

    # 状态里的角度是外法线的方向。R 的第一列就是外法线,
    # 所以直接取 atan2(R[1,0], R[0,0]) 即可
    # (老代码写的 atan2(-R[1,0], -R[0,0]) + pi 和这个完全等价: 双负号本身已经带了 pi)
    yaw = _wrap_angle(math.atan2(R_armor2ekf[1, 0], R_armor2ekf[0, 0]))
    return position, yaw, mean_error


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
    # 非有限值(IMU 补偿/EKF 发散时可能出现)同样跳过, 避免 projectPoints 产生 NaN
    if not np.isfinite(R_armor2camera).all() or not np.isfinite(T_armor2camera).all():
        return

    rvec, _ = cv2.Rodrigues(R_armor2camera)
    projected, _ = cv2.projectPoints(
        OBJECT_POINTS,
        rvec,
        T_armor2camera,
        CAMERA_MATRIX,
        DISTORTION_COEFFS,
    )
    if not np.isfinite(projected).all():
        return
    points = projected.reshape(-1, 2).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(image, [points], True, color, 2, cv2.LINE_AA)

    center, _ = cv2.projectPoints(
        np.zeros((1, 3), dtype=np.float64),
        rvec,
        T_armor2camera,
        CAMERA_MATRIX,
        DISTORTION_COEFFS,
    )
    if not np.isfinite(center).all():
        return
    center_x, center_y = center.reshape(2)
    cv2.circle(image, (int(center_x), int(center_y)), 6, color, -1)


def draw_model(image, track_result, rotation_to_ref=None):
    """画出 EKF 推出的四块装甲板, 统一用浅紫色"""
    if rotation_to_ref is None:
        rotation_to_ref = track_result.rotation_to_ref
    translation_to_ref = track_result.translation_to_ref
    # OpenCV 是 BGR 顺序: 这里是 (B=255, G=140, R=205), 对应的 RGB 是 (205, 140, 255)
    for R_armor2ekf, T_armor2ekf in track_result.plates:
        if rotation_to_ref is not None:
            R_armor2ekf = rotation_to_ref.T @ R_armor2ekf
            offset = (np.zeros(3) if translation_to_ref is None else translation_to_ref)
            T_armor2ekf = rotation_to_ref.T @ (T_armor2ekf - offset)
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


class FrameItem:
    """一帧里某一块装甲板的中间结果, 方便调试和以后接云台"""

    def __init__(self, box, corners, refined, info, detection, detection_error):
        self.box = box
        self.corners = corners
        self.refined = refined
        self.info = info
        self.detection = detection
        # 这块板 PnP 失败的原因, 成功时为 None
        self.detection_error = detection_error


class ArmorVision:
    """
    识别 + 滤波的完整流水线, 一行调用拿到目标位姿

        vision = ArmorVision()
        result = vision.process(frame, timestamp)
        if result.track is not None:
            aim = aim_from_result(result.track)
    """

    def __init__(self, model_path=None, armor_radius=DEFAULT_ARMOR_RADIUS,
                 use_filter=True):
        # 置信度/输入尺寸/每帧上限都从顶部"调参总入口 ② 检测"取, 改那一处即可
        # 模型默认用 DETECTION_MODEL(可以是 .pt / .onnx / .engine)
        self.detector = armorDetector(
            model_path=model_path if model_path is not None else DETECTION_MODEL,
            confidence_threshold=DETECTION_CONFIDENCE,
            image_size=DETECTION_IMAGE_SIZE,
            max_targets=DETECTION_MAX_TARGETS,
        )
        self.detector.warmup()
        self.tracker = ArmorTracker(armor_radius=armor_radius)
        self.use_filter = use_filter

        # IMU 云台补偿(可选): 读串口四元数, 把相机系板子位姿转到静止参考系
        self.imu = None
        self.imu_enabled = USE_IMU_COMPENSATION and _HAS_IMU
        self.imu_last_ref_id = None
        if self.imu_enabled:
            try:
                self.imu = ImuReceiver()
                if not self.imu.available:
                    self.imu_enabled = False
            except Exception as exc:
                print("[IMU] 初始化失败, 关闭云台补偿: %s" % exc)
                self.imu_enabled = False

    def reset(self):
        self.tracker.reset()
        if self.imu is not None:
            self.imu_last_ref_id = None

    def process(self, frame, timestamp, refine=True, forced_method=None,
                want_panel=False):
        """
        处理一帧

        返回一个对象: .items 每块板的中间结果, .detections PnP 结果,
        .track 滤波后的位姿(None 表示还没有可信目标), .panel 调试面板数据
        """
        result = FrameResult()
        imu_q = None

        # Pick one coordinate system for this frame before solving any plate.
        # A stale IMU never switches a reference-frame tracker to camera data.
        imu_ready = not self.imu_enabled
        if self.imu_enabled and self.imu is not None:
            imu_q, ref_id, flags = self.imu.read_quaternion()
            if (ref_id is not None and self.imu_last_ref_id is not None
                    and ref_id != self.imu_last_ref_id):
                print("[IMU] Reference changed; reset vehicle tracker")
                self.tracker.reset()
            if ref_id is not None:
                self.imu_last_ref_id = ref_id
            imu_ready = (imu_q is not None
                         and self.imu.is_fresh(IMU_FRESH_MAX_AGE_S))
            if imu_ready:
                (result.rotation_to_ref,
                 result.translation_to_ref) = imu_transform_to_ref(imu_q)
                result.imu_quaternion = np.asarray(imu_q, dtype=np.float64).copy()

        for order, (box, corners) in enumerate(self.detector.detect_with_boxes(frame)):
            # 调试面板只画第一块, 多了画面放不下
            refined, info, panel = refine_corners(
                frame, box, corners,
                forced_method if refine else "off",
                want_panel and order == 0,
            )
            if order == 0:
                result.panel = panel

            detection = build_detection(
                refined, result.rotation_to_ref, result.translation_to_ref
            )
            result.items.append(
                FrameItem(box, corners, refined, info, detection, None)
            )
            if detection is not None and imu_ready:
                result.detections.append(detection)

        if self.use_filter:
            track = self.tracker.update(timestamp, result.detections)
            # Continue internal prediction during brief IMU loss, but no overlay
            # or camera-relative output is valid without the current attitude.
            if imu_ready:
                result.track = track
                if track is not None:
                    track.rotation_to_ref = result.rotation_to_ref
                    track.translation_to_ref = result.translation_to_ref

        return result


class FrameResult:
    """一帧的处理结果"""

    def __init__(self):
        self.items = []
        self.detections = []
        self.track = None
        self.panel = None
        self.rotation_to_ref = None
        self.translation_to_ref = None
        self.imu_quaternion = None

    @property
    def aim(self):
        """云台要的 (yaw, pitch, distance), 没有目标时返回 None"""
        return aim_from_result(self.track)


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


def report_camera(camera, sample=15):
    """
    打开相机后先量一下"亮不亮 / 糊不糊", 把判断依据直接打出来

    画面暗和高速丢检其实是同一个问题的两面:
      曝光长 -> 亮, 但拖影重, 高速一转就糊成一团, YOLO 检不到
      曝光短 -> 拖影小, 但进光少, 画面黑, 信噪比不够也检不到
    这段就是把这笔账算清楚, 让你知道现在缺的是"光"还是"参数"。
    """
    frames = []
    stamps = []
    for _ in range(sample):
        frame, timestamp = camera.read()
        if frame is None:
            continue
        frames.append(frame)
        stamps.append(timestamp)

    if not frames:
        print("[camera] 取不到画面: 相机可能被别的程序占用, 或没插好")
        return

    gray = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames])
    mean = float(gray.mean())
    dark = float((gray < 25).mean()) * 100.0
    sat = float((gray > 245).mean()) * 100.0

    fps = 0.0
    if len(stamps) >= 2:
        deltas = np.diff(np.asarray(stamps, dtype=np.float64))
        deltas = deltas[deltas > 0]
        if len(deltas):
            fps = 1.0 / float(np.median(deltas))

    # 相机自己报告的增益上限, 用来判断还有没有提亮余量
    gain_limit = None
    try:
        from ctypes import byref, memset, sizeof
        from HikCamera import MVCC_FLOATVALUE

        value = MVCC_FLOATVALUE()
        memset(byref(value), 0, sizeof(value))
        if camera.cam.MV_CC_GetFloatValue("Gain", value) == 0:
            gain_limit = float(value.fMax)
    except Exception:
        pass

    print(
        "[camera] 曝光 %.0f us | 增益 %.1f%s dB | gamma %.2f | 目标 %.0f fps"
        % (
            EXPOSURE_TIME_US,
            GAIN_DB,
            "" if gain_limit is None else "/%.1f" % gain_limit,
            CAMERA_GAMMA,
            TARGET_FPS,
        )
    )
    print(
        "[camera] 画面: 亮度 %.1f/255  近黑 %.1f%%  过曝 %.1f%%  实测 %.1f fps"
        % (mean, dark, sat, fps)
    )

    # 曝光超过一帧的时间就没法按目标帧率跑了
    longest = 1e6 / TARGET_FPS
    if EXPOSURE_TIME_US > longest:
        print(
            "[camera] 注意: 曝光 %.0f us 超过 1/%.0f s(%.0f us), 实际只能跑 %.0f fps"
            % (EXPOSURE_TIME_US, TARGET_FPS, longest, 1e6 / EXPOSURE_TIME_US)
        )

    # 拖影预算: 拖影像素 ≈ 焦距 × 角速度 × 曝光时间
    focal = float(CAMERA_MATRIX[0, 0])
    lines = []
    for speed in (100, 200, 300):
        blur = focal * math.tan(math.radians(speed) * EXPOSURE_TIME_US / 1e6)
        lines.append("%d度/秒 -> %.0f px" % (speed, blur))
    print("[camera] 拖影(按当前曝光): " + " | ".join(lines))

    # 反推: 想压到 30 px 以内, 曝光最多能给多少
    budget = []
    for speed in (100, 200, 300):
        us = 1e6 * math.atan(30.0 / focal) / math.radians(speed)
        budget.append("%d度/秒 <= %.0f us" % (speed, us))
    print("[camera] 想拖影<30px: " + " | ".join(budget))

    if mean < 40 or dark > 35:
        print(
            "[camera] 判断: 进光量不足。增益已基本到顶, 再提亮只能靠加补光/开大光圈;"
        )
        print(
            "[camera]       强行压短曝光只会更黑, 所以高速丢检要先解决光, 再谈参数"
        )


def camera_worker(frame_queue, stop_event, error_queue):
    """独占 HikCamera, 只负责取流, 保证 SDK 内部队列不被堆积"""
    try:
        # 延迟导入: 没有海康 SDK 的机器也能 import 这个模块跑离线测试
        from HikCamera import HikCamera

        with HikCamera(
            exposure_us=EXPOSURE_TIME_US,
            gain_db=GAIN_DB,
            target_fps=TARGET_FPS,
            width=IMAGE_WIDTH,
            height=IMAGE_HEIGHT,
            gamma=CAMERA_GAMMA,
        ) as camera:
            # 先自检一段(约 15 帧), 把亮度/帧率/拖影预算打到控制台
            report_camera(camera)

            while not stop_event.is_set():
                frame, timestamp = camera.read()
                if frame is None:
                    continue
                put_latest(frame_queue, (timestamp, frame))
    except Exception as exc:
        error_queue.put(f"[camera] {exc}")
        stop_event.set()


def run(
    debug_panel=True,
    use_filter=True,
    use_refine=True,
    show=True,
    max_frames=None,
    stream_port=0,
):
    """
    一行跑起来: 打开海康相机 -> 识别 -> PnP -> 滤波 -> 显示窗口

    参数说明
    --------
    debug_panel : 是否显示左下角四种二值化的小图, 按 d 也能切换
    use_filter  : 是否开 EKF, 关掉就只看单帧识别, 按 k 也能切换
    use_refine  : 是否做数字角点细化, 关掉直接用 YOLO 关键点, 按 r 也能切换
    show        : 是否开窗口。设为 False 就只跑流程(线程/相机照常)
    max_frames  : 跑多少帧后自动退出, None 表示一直跑到按 q

    按键: q/ESC 退出, d 面板, r 细化, k 滤波, 1~4 指定二值化, 0 自动
    """
    frame_queue = queue.Queue(maxsize=1)
    error_queue = queue.Queue()
    stop_event = threading.Event()

    vision = ArmorVision(use_filter=use_filter)
    program_start = time.perf_counter()
    fire_arbiter = FireArbiter()
    print("[init] YOLO 就绪, 等待相机画面", flush=True)
    print("[SERIAL TX] angle frame enabled; fire 电平由瞄准裁决决定", flush=True)

    # ---- HTTP MJPEG 推流(可选) ----
    # 相机是独占的, 所以推流必须在本进程里做; 推的是**画完 HUD/框**的帧,
    # 这样远程看得到全部调试信息, 不只是原始画面。
    stream = None
    if stream_port:
        try:
            from stream_server import StreamServer
            stream = StreamServer(port=int(stream_port)).start()
        except Exception as exc:
            print("[stream] 启动失败:", exc, flush=True)
            stream = None

    camera_thread = threading.Thread(
        target=camera_worker,
        args=(frame_queue, stop_event, error_queue),
        name="camera",
        daemon=True,
    )
    camera_thread.start()

    if show:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, DISPLAY_WIDTH, DISPLAY_HEIGHT)

    show_panel = debug_panel
    refine_enabled = use_refine
    filter_enabled = use_filter
    forced_method = None

    frame_count = 0
    fps_value = 0.0
    fps_time = cv2.getTickCount()
    frames_done = 0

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
                vision.use_filter = filter_enabled
                vision.reset()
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
                if not camera_thread.is_alive():
                    # 相机线程已经挂了又没有错误消息, 别死等
                    if not error_queue.empty():
                        continue
                continue

            result = vision.process(
                frame, timestamp,
                refine=refine_enabled,
                forced_method=forced_method,
                want_panel=show_panel,
            )

            angle_tx_status = "TX --"
            if (result.track is not None and result.imu_quaternion is not None
                    and vision.imu is not None and vision.imu.is_fresh(IMU_FRESH_MAX_AGE_S)):
                angle_delta = angle_delta_from_imu_reference(
                    result.track, result.imu_quaternion
                )
                if angle_delta is not None:
                    yaw_delta, pitch_delta = angle_delta
                    # 开火裁决: 由瞄准可信度 + 对准误差 + 距离 + 去抖 共同决定 fire 电平
                    aim = aim_from_result(result.track)
                    should_fire = fire_decision(aim, yaw_delta, pitch_delta)
                    fire = fire_arbiter.update(should_fire)
                    timestamp_ms = max(0, int((timestamp - program_start) * 1000.0))
                    sent = False
                    if SERIAL_TX_ENABLED:
                        sent = vision.imu.send_angle_delta(
                            yaw_delta, pitch_delta, timestamp_ms, fire=fire
                        )
                    if not SERIAL_TX_ENABLED:
                        angle_tx_status = (
                            "TX disabled  (would send yaw %+6.2f pitch %+6.2f deg fire=%d)"
                            % (math.degrees(yaw_delta), math.degrees(pitch_delta),
                               1 if fire else 0))
                    else:
                        angle_tx_status = (
                            "TX yaw %+6.2f pitch %+6.2f deg t=%dms fire=%d"
                            % (math.degrees(yaw_delta), math.degrees(pitch_delta),
                               timestamp_ms, 1 if fire else 0)
                            if sent else "TX ERROR")

            lines = []
            for order, item in enumerate(result.items):
                lines.append(
                    "#%d %-8s %s cost %.2f area %.2f shift %.2f pnp %s"
                    % (
                        order,
                        item.info["method"],
                        "OK" if item.info["accept"] else "--",
                        item.info["cost"],
                        item.info.get("area_ratio", 0.0),
                        item.info.get("shift_ratio", 0.0),
                        "yes" if item.detection is not None else "no ",
                    )
                )

            for item in result.items:
                draw_detection(frame, item.box, item.corners, item.refined, item.info)

            if show_panel:
                draw_panel(frame, result.panel)

            if result.track is not None:
                draw_model(frame, result.track, result.rotation_to_ref)
                matched = result.track.matched_plate[1]
                dz_text = " ".join("%+.3f" % v for v in vision.tracker.plate_dz)
                lines.append(
                    "id %d  x %+.2f y %+.2f z %+.2f  yaw %+.1f"
                    % (
                        result.track.matched_id,
                        matched[0], matched[1], matched[2],
                        math.degrees(vision.tracker.x[6]),
                    )
                )
                lines.append("plate dz " + dz_text)
                da_text = " ".join(
                    "%+.1f" % math.degrees(v) for v in vision.tracker.plate_da
                )
                lines.append(
                    "plate da " + da_text + "   r %.3f m" % vision.tracker.radius
                )
                aim = aim_from_result(result.track)
                if aim is not None and aim["yaw_std_deg"] is not None:
                    lines.append(
                        "aim yaw %+.2f+-%.2f  pitch %+.2f+-%.2f  %s"
                        % (
                            aim["yaw_deg"], aim["yaw_std_deg"],
                            aim["pitch_deg"], aim["pitch_std_deg"],
                            "trusted" if aim["trusted"] else "weak",
                        )
                    )

            imu_status = "imu off"
            if vision.imu_enabled and vision.imu is not None:
                if vision.imu.is_fresh(IMU_FRESH_MAX_AGE_S):
                    imu_status = "imu LIVE ok:%d" % vision.imu.good_frames
                else:
                    imu_status = "imu STALE(crcErr:%d)" % vision.imu.bad_crc
            lines.insert(0, "FPS %5.1f  refine %s  filter %s  %s  %s" % (
                fps_value,
                "on " if refine_enabled else "off",
                "on " if filter_enabled else "off",
                "auto" if forced_method is None else forced_method,
                imu_status,
            ))
            lines.append(angle_tx_status)

            frames_done += 1
            frame_count += 1
            elapsed = (cv2.getTickCount() - fps_time) / cv2.getTickFrequency()
            if elapsed >= 0.5:
                fps_value = frame_count / elapsed
                frame_count = 0
                fps_time = cv2.getTickCount()

            if show or stream is not None:
                draw_hud(frame, lines)
            if stream is not None:
                stream.publish(frame)
            if show:
                cv2.imshow(WINDOW_NAME, frame)

            if max_frames is not None and frames_done >= max_frames:
                break

    except KeyboardInterrupt:
        pass
    except Exception as exc:
        print(f"[ERROR] {exc}")
    finally:
        stop_event.set()

        if camera_thread.is_alive():
            camera_thread.join(timeout=1.0)

        if show:
            cv2.destroyAllWindows()
        if stream is not None:
            stream.close()


# 兼容旧习惯: 以前是 python test.py 直接跑
main = run


if __name__ == "__main__":
    import sys as _sys
    _stream = 0
    _show = True
    for _i, _a in enumerate(_sys.argv):
        if _a == "--stream" and _i + 1 < len(_sys.argv):
            _stream = int(_sys.argv[_i + 1])
        elif _a.startswith("--stream="):
            _stream = int(_a.split("=", 1)[1])
        elif _a == "--no-show":
            _show = False
    # Linux 且没有 X 显示(SSH 无头)时 cv2.imshow 会直接崩, 自动关掉窗口
    if os.name != "nt" and not os.environ.get("DISPLAY"):
        _show = False
    run(show=_show, stream_port=_stream)
