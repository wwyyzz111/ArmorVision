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


#————————————————————————————————————————— SDK 路径 —————————————————————————————————————————
MVS_BIN = r"C:\Program Files (x86)\Common Files\MVS\Runtime\Win64_x64"
MV_IMPORT = r"D:\CvLearning\SourceCode\MVS_HIK_sdk\MVS\Development\Samples\Python\MvImport"
#————————————————————————————————————————————————————————————————————————————————————————————


os.environ["PATH"] = MVS_BIN + os.pathsep + os.environ.get("PATH", "")
if hasattr(os, "add_dll_directory"):
    os.add_dll_directory(MVS_BIN)
sys.path.insert(0, MV_IMPORT)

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

# 取流
TARGET_FPS = 120.0                   # 目标帧率
GRAB_TIMEOUT_MS = 50                 # 取流超时(毫秒)
#————————————————————————————————————————————————————————————————————————————————————————————


class HikCamera:

    def __init__(self):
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

            # 枚举设备并直接使用第一台海康相机
            device_list = MV_CC_DEVICE_INFO_LIST()
            MvCamera.MV_CC_EnumDevices(MV_USB_DEVICE, device_list)
            dev_info = cast(device_list.pDeviceInfo[0], POINTER(MV_CC_DEVICE_INFO)).contents

            # 创建相机句柄并打开设备
            self.cam = MvCamera()
            self.cam.MV_CC_CreateHandle(dev_info)
            self.handle_created = True
            self.cam.MV_CC_OpenDevice(ACCESS_MODE, 0)
            self.device_opened = True

            # 固定为连续采集和手动曝光/增益
            self.cam.MV_CC_SetEnumValue("TriggerMode", 0)
            self.cam.MV_CC_SetEnumValue("ExposureAuto", 0)
            self.cam.MV_CC_SetEnumValue("GainAuto", 0)
            self.cam.MV_CC_SetFloatValue("ExposureTime", EXPOSURE_TIME_US)
            self.cam.MV_CC_SetFloatValue("Gain", GAIN_DB)

            # 分辨率会影响 PayloadSize, 因此必须在获取 PayloadSize 前设置
            self.cam.MV_CC_SetIntValue("Width", IMAGE_WIDTH)
            self.cam.MV_CC_SetIntValue("Height", IMAGE_HEIGHT)
            self.cam.MV_CC_SetEnumValue("PixelFormat", PixelType_Gvsp_BayerRG8)
            self.cam.MV_CC_SetBoolValue("AcquisitionFrameRateEnable", True)
            self.cam.MV_CC_SetFloatValue("AcquisitionFrameRate", TARGET_FPS)

            # PayloadSize 是一帧原始图像最多需要的字节数
            payload = MVCC_INTVALUE_EX()
            memset(byref(payload), 0, sizeof(payload))
            self.cam.MV_CC_GetIntValueEx("PayloadSize", payload)

            # 原始图像缓冲区和 BGR 转换缓冲区均只分配一次, 每帧复用
            self.payload_size = payload.nCurValue
            self.raw_buf = (c_ubyte * self.payload_size)()
            self.frame_info = MV_FRAME_OUT_INFO_EX()
            self.convert = MV_CC_PIXEL_CONVERT_PARAM()
            self.bgr_size = IMAGE_WIDTH * IMAGE_HEIGHT * 3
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

            # 使用主机成功取到完整帧的时刻作为时间戳
            timestamp = time.monotonic()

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