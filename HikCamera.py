# -*- coding: utf-8 -*-
import os
import sys
import time
import threading
import numpy as np
from ctypes import *


"""
Hikcamera 类调用海康相机取流

>> 无传入
   输出: BGR 图像, 时间戳

运行过程中所有可能会发生的客观错误全部忽略
*不管什么原因: 开关失败直接崩溃, 取流失败返回 None*
"""


#————————————————————————————————— 时间戳时钟 —————————————————————————————————
# 取帧时间戳必须用 perf_counter, 不能用 monotonic:
#   Windows 上 Python 3.9 的 time.monotonic() 分辨率是 15.6 ms(实测最小步进 16000 us),
#   而 time.perf_counter() 是 1 us. 用 monotonic 会给每帧时间戳带来 ±7.8 ms 量化误差:
#     1) EKF 的 dt 被量化成 31.2 / 46.8 ms 两档, 速度与角速度估计跟着抖;
#     2) 和 IMU(1 kHz, 微秒级板载时间戳)做时间对齐时, 这一项就是误差天花板,
#        300°/s 下 7.8 ms = 2.3° 的方位误差, 比 AIM_TRUST_DEG(3.0) 还大一截.
# 换时钟只影响"时间戳这个数", 所有使用方都只做减法, 不依赖绝对零点.
TIMESTAMP_CLOCK = time.perf_counter
#——————————————————————————————————————————————————————————————————————————————


#————————————————————————————————————————— SDK 路径 —————————————————————————————————————————
# 一般不用改这里: 会自动在常见位置和所有盘符下找 MVS 的 Python SDK。
# 自动查找失败时, 把下面的 MVS_ROOT_OVERRIDE 改成你的安装目录
# (含 Development 文件夹的那一层, 例如 r"D:\mvs\MVS"), 或设置环境变量 MVS_ROOT。
MVS_ROOT_OVERRIDE = None
MVS_RUNTIME_OVERRIDE = None
#————————————————————————————————————————————————————————————————————————————————————————————


def _is_mvimport(path):
    """目录里同时有这两个文件才算有效的 MvImport"""
    return bool(
        path
        and os.path.isfile(os.path.join(path, "MvCameraControl_class.py"))
        and os.path.isfile(os.path.join(path, "CameraParams_header.py"))
    )


def _is_runtime(path):
    """运行时目录里必须有相机控制 DLL"""
    return bool(path and (os.path.isfile(os.path.join(path, "MvCameraControl.dll")) or os.path.isfile(os.path.join(path, "libMvCameraControl.so"))))


def _candidate_roots():
    """MVS 安装根目录(含 Development 的那一层)的候选列表"""
    roots = []

    # 1) 显式指定 / 环境变量优先
    for item in (MVS_ROOT_OVERRIDE, os.environ.get("MVS_ROOT")):
        if item:
            roots.append(item)

    # 2) 常见安装位置
    for base in (
        r"C:\Program Files (x86)",
        r"C:\Program Files",
        r"D:\mvs",
        r"C:\mvs",
    ):
        roots.append(base)
        roots.append(os.path.join(base, "MVS"))

    # 3) 扫所有盘符根目录, 找 mvs / MVS 文件夹
    for letter in "CDEFGH":
        drive = letter + ":\\"
        if not os.path.isdir(drive):
            continue
        try:
            for name in os.listdir(drive):
                if name.lower() == "mvs":
                    roots.append(os.path.join(drive, name))
                    roots.append(os.path.join(drive, name, "MVS"))
        except OSError:
            continue


    # 4) Linux / Jetson: /opt/MVS 布局
    for arch in ("aarch64", "x64", "amd64", "arm64"):
        d = os.path.join("/opt/MVS", "Samples", arch, "Python", "MvImport")
        if os.path.isdir(d):
            roots.append(d)
            roots.append("/opt/MVS")
    return roots


def _locate_sdk():
    """返回 (MVS 根目录, 运行时 DLL 目录, MvImport 目录), 找不到的项为 None"""
    root = mvimport = None

    # 先定 MvImport, 判据最严格
    for cand in _candidate_roots():
        if _is_mvimport(cand):
            root, mvimport = cand, cand
            break
        sub = os.path.join(cand, "Development", "Samples", "Python", "MvImport")
        if _is_mvimport(sub):
            root, mvimport = cand, sub
            break

    # 再定运行时 DLL 目录
    runtime_candidates = [
        "/opt/MVS/lib/aarch64",
        "/opt/MVS/lib",
        r"C:\Program Files (x86)\Common Files\MVS\Runtime\Win64_x64",
        r"C:\Program Files\Common Files\MVS\Runtime\Win64_x64",
        r"C:\Program Files (x86)\MVS\Runtime\Win64_x64",
        r"C:\Program Files\MVS\Runtime\Win64_x64",
    ]
    if MVS_RUNTIME_OVERRIDE:
        runtime_candidates.insert(0, MVS_RUNTIME_OVERRIDE)
    if root:
        runtime_candidates.insert(0, os.path.join(root, "Runtime", "Win64_x64"))

    runtime = next((c for c in runtime_candidates if _is_runtime(c)), None)
    return root, runtime, mvimport


MVS_ROOT, MVS_RUNTIME, MV_IMPORT = _locate_sdk()

if MV_IMPORT is None or MVS_RUNTIME is None:
    raise ImportError(
        "\n".join([
            "找不到海康 MVS 相机的 Python SDK, 无法打开相机。",
            "",
            "  MvImport 目录 : %s" % (MV_IMPORT or "未找到"),
            "  运行时 DLL目录: %s" % (MVS_RUNTIME or "未找到"),
            "",
            "处理办法(任选一种):",
            "  1) 安装 MVS 客户端后重跑(官网可下, 安装时勾选 Python 示例);",
            "  2) 打开 HikCamera.py, 把 MVS_ROOT_OVERRIDE 改成你的安装目录,",
            '     例如 MVS_ROOT_OVERRIDE = r"D:\\mvs\\MVS"  (含 Development 的那一层);',
            "  3) 设环境变量 MVS_ROOT 指向同一目录, 然后重开终端。",
        ])
    )

os.environ["PATH"] = MVS_RUNTIME + os.pathsep + os.environ.get("PATH", "")
if hasattr(os, "add_dll_directory"):
    os.add_dll_directory(MVS_RUNTIME)
sys.path.insert(0, MV_IMPORT)

if os.name == "posix":
    # Linux/Jetson: MVS 的 Python 包装靠这个环境变量找 libMvCameraControl.so
    if os.path.isdir("/opt/MVS/lib/aarch64"):
        os.environ.setdefault("MVCAM_COMMON_RUNENV", "/opt/MVS/lib")
    import ctypes as _ct
    for _d in ("/opt/MVS/lib/aarch64", "/opt/MVS/lib"):
        _so = os.path.join(_d, "libMvCameraControl.so")
        if os.path.isfile(_so):
            try:
                _ct.CDLL(_so, mode=_ct.RTLD_GLOBAL)
            except OSError:
                pass
            break

from MvCameraControl_class import *


#————————————————————————————————————————— 参数设置 ——————————————————————————————————————————
# 访问权限
ACCESS_MODE = MV_ACCESS_Control

# 图像分辨率
IMAGE_WIDTH = 1440                   # 图像宽度(像素)
IMAGE_HEIGHT = 1080                  # 图像高度(像素)

# 曝光 / 增益
EXPOSURE_TIME_US = 15000.0            # 手动曝光时间(微秒)
GAIN_DB = 16.0                       # 手动增益(dB)

# Gamma: 小于 1 提亮暗部, 大于 1 压暗。默认 0.7 已经提亮,
# 再往小调画面会更亮, 但对比度下降(实测会明显降低检测置信度), 不要低于 0.5
GAMMA = 0.7

# 取流
TARGET_FPS = 120.0                   # 目标帧率
GRAB_TIMEOUT_MS = 50                 # 取流超时(毫秒)
#————————————————————————————————————————————————————————————————————————————————————————————


class HikCamera:

    def __init__(self, exposure_us=None, gain_db=None, target_fps=None,
                 width=None, height=None, gamma=None):
        """
        曝光/增益/帧率/分辨率/gamma 都可以从外面传, 不传就用本文件顶部的默认值。

        平时不用从这里改: main.py 顶部的"调参总入口 ① 相机"会把这些值传进来,
        所以调曝光只需要改 main.py 那一处。
        """
        # 采集参数: None 表示沿用本文件顶部的默认常量
        self.exposure_us = EXPOSURE_TIME_US if exposure_us is None else float(exposure_us)
        self.gain_db = GAIN_DB if gain_db is None else float(gain_db)
        self.target_fps = TARGET_FPS if target_fps is None else float(target_fps)
        self.width = IMAGE_WIDTH if width is None else int(width)
        self.height = IMAGE_HEIGHT if height is None else int(height)
        self.gamma = GAMMA if gamma is None else float(gamma)

        # 记录设备所处阶段, close() 会按这些状态依次释放资源
        # 同一实例只应由一个采集线程使用, 锁用于阻止意外的并发 SDK 调用
        self._io_lock = threading.Lock()
        self.cam = None
        self.handle_created = False
        self.device_opened = False
        self.grabbing = False
        self.payload_size = 0
        self.raw_buf = None
        self.bgr_buf = None
        self.bgr_size = 0
        self.frame_info = None
        self.convert = None

    def open(self):
        with self._io_lock:
            # 已打开时直接返回, 避免覆盖正在使用的相机句柄
            if self.cam is not None:
                return

            # 枚举 USB 和 GigE 相机。先检查返回码/数量，避免空设备表解引用空指针。
            device_list = MV_CC_DEVICE_INFO_LIST()
            layer_types = MV_USB_DEVICE | MV_GIGE_DEVICE
            ret = MvCamera.MV_CC_EnumDevices(layer_types, device_list)
            if ret != 0:
                raise RuntimeError("MVS 枚举设备失败: 0x%08x" % ret)
            if device_list.nDeviceNum <= 0:
                raise RuntimeError(
                    "MVS 没有枚举到 USB/GigE 相机；请先确认 MVS 客户端能看到相机，"
                    "并关闭其它占用相机的程序。"
                )
            dev_info = cast(device_list.pDeviceInfo[0], POINTER(MV_CC_DEVICE_INFO)).contents

            # 创建相机句柄并打开设备
            self.cam = MvCamera()
            ret = self.cam.MV_CC_CreateHandle(dev_info)
            if ret != 0:
                self.cam = None
                raise RuntimeError("MVS 创建相机句柄失败: 0x%08x" % ret)
            self.handle_created = True
            ret = self.cam.MV_CC_OpenDevice(ACCESS_MODE, 0)
            if ret != 0:
                self.cam.MV_CC_DestroyHandle()
                self.cam = None
                self.handle_created = False
                raise RuntimeError(
                    "MVS 打开相机失败: 0x%08x；检查设备占用和访问权限" % ret
                )
            self.device_opened = True

            # 固定为连续采集和手动曝光/增益
            self.cam.MV_CC_SetEnumValue("TriggerMode", 0)
            self.cam.MV_CC_SetEnumValue("ExposureAuto", 0)
            self.cam.MV_CC_SetEnumValue("GainAuto", 0)
            self.cam.MV_CC_SetFloatValue("ExposureTime", self.exposure_us)
            self.cam.MV_CC_SetFloatValue("Gain", self.gain_db)

            # gamma 是传感器内部查表, 改完立刻生效; 部分固件需要打开 GammaEnable
            self.cam.MV_CC_SetBoolValue("GammaEnable", True)
            self.cam.MV_CC_SetFloatValue("Gamma", self.gamma)

            # 分辨率会影响 PayloadSize, 因此必须在获取 PayloadSize 前设置
            self.cam.MV_CC_SetIntValue("Width", self.width)
            self.cam.MV_CC_SetIntValue("Height", self.height)
            self.cam.MV_CC_SetEnumValue("PixelFormat", PixelType_Gvsp_BayerRG8)
            self.cam.MV_CC_SetBoolValue("AcquisitionFrameRateEnable", True)
            self.cam.MV_CC_SetFloatValue("AcquisitionFrameRate", self.target_fps)

            # PayloadSize 是一帧原始图像最多需要的字节数
            payload = MVCC_INTVALUE_EX()
            memset(byref(payload), 0, sizeof(payload))
            self.cam.MV_CC_GetIntValueEx("PayloadSize", payload)

            # 原始图像缓冲区和 BGR 转换缓冲区均只分配一次, 每帧复用
            self.payload_size = payload.nCurValue
            self.raw_buf = (c_ubyte * self.payload_size)()
            self.frame_info = MV_FRAME_OUT_INFO_EX()
            self.convert = MV_CC_PIXEL_CONVERT_PARAM()
            self.bgr_size = self.width * self.height * 3
            self.bgr_buf = (c_ubyte * self.bgr_size)()

            # 启动连续取流
            self.cam.MV_CC_StartGrabbing()
            self.grabbing = True

    def read(self):
        """
        成功返回拥有独立内存的 (BGR图像, monotonic时间戳)
        失败返回 (None, None)
        """
        with self._io_lock:
            if (
                self.cam is None
                or self.payload_size <= 0
                or self.raw_buf is None
            ):
                # 相机句柄无效或尚未完成初始化
                return None, None

            memset(byref(self.frame_info), 0, sizeof(self.frame_info))

            # 等待一帧数据, 超时或取流失败时直接返回空帧
            ret = self.cam.MV_CC_GetOneFrameTimeout(
                self.raw_buf, self.payload_size, self.frame_info, GRAB_TIMEOUT_MS
            )
            if ret != 0:
                return None, None

            # 使用主机成功取到完整帧的时刻作为时间戳(见文件顶部的 TIMESTAMP_CLOCK 说明)
            timestamp = TIMESTAMP_CLOCK()

            width = self.frame_info.nWidth
            height = self.frame_info.nHeight
            bgr_size = width * height * 3

            # BGR8 图像可直接包装为 NumPy 数组, 其他像素格式需要先经 SDK 转换
            if self.frame_info.enPixelType == PixelType_Gvsp_BGR8_Packed:
                image_buffer = self.raw_buf
            else:
                memset(byref(self.convert), 0, sizeof(self.convert))
                self.convert.nWidth = width
                self.convert.nHeight = height
                self.convert.pSrcData = cast(self.raw_buf, POINTER(c_ubyte))
                self.convert.nSrcDataLen = self.frame_info.nFrameLen
                self.convert.enSrcPixelType = self.frame_info.enPixelType
                self.convert.enDstPixelType = PixelType_Gvsp_BGR8_Packed
                self.convert.pDstBuffer = cast(self.bgr_buf, POINTER(c_ubyte))
                self.convert.nDstBufferSize = self.bgr_size

                ret = self.cam.MV_CC_ConvertPixelType(self.convert)
                if ret != 0:
                    return None, None

                image_buffer = self.bgr_buf

            image = np.frombuffer(
                image_buffer, dtype=np.uint8, count=bgr_size
            ).reshape((height, width, 3))

            # 返回独立副本, 下一帧不会覆盖已交给其他线程的图像
            return image.copy(), timestamp

    def close(self):
        with self._io_lock:
            # 按停止取流、关闭设备、销毁句柄的顺序释放资源
            if self.cam is not None:
                if self.grabbing:
                    self.cam.MV_CC_StopGrabbing()
                    self.grabbing = False

                if self.device_opened:
                    self.cam.MV_CC_CloseDevice()
                    self.device_opened = False

                if self.handle_created:
                    self.cam.MV_CC_DestroyHandle()
                    self.handle_created = False

            self.cam = None
            self.payload_size = 0
            self.raw_buf = None
            self.bgr_buf = None
            self.bgr_size = 0
            self.frame_info = None
            self.convert = None

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
