# -*- coding: utf-8 -*-
"""
BMI088 IMU 实时串口读取模块。

协议与 src/BMI088/calibrate.py 的 deframe() 完全一致：
    帧头 5A A5, 帧长 29 字节, CRC16/CCITT-FALSE(0x1021/0xFFFF),
    四元数 [w,x,y,z] 位于 offset 9~24 (4 个 float32 小端),
    offset 25 = ref_id, offset 26 = flags (bit0 = VALID)。

对外提供:
    ImuReceiver.read_quaternion() -> (q[4] wxyz, ref_id, flags) 或 (None, None, None)
    ImuReceiver.is_fresh(max_age_s) -> bool  数据是否新鲜(判活)
    ImuReceiver.ref_id_changed()   -> bool   姿态参考是否刚重建过

四元数含义(见 BMI088.h / TODO.md):
    q = R_chip2ref, 即 IMU 芯片(随云台转) -> 上电自拟参考系(+Z 竖直向上)。
    因为 IMU 固定在云台上、与炮口同轴同向(只有轴向几厘米平移),
    所以「IMU 系 ≈ 炮口系」, 用 q 反解云台转动是成立的。

依赖: pyserial (pip install pyserial)
"""

import struct
import time

import numpy as np

# ————————————— 串口参数(与主控固件一致) —————————————
import os
SERIAL_PORT = os.environ.get("IMU_PORT") or (
    "COM10" if os.name == "nt" else "/dev/ttyTHS0")
# 换机器/换口: 设环境变量 IMU_PORT 即可, 不用改文件。
# Jetson: /dev/ttyTHS0 @921600 实测有 5A A5 帧; Windows: CH347 A 口 = COM10。
# 注意: 实测 IMU 固件实际波特率是 921600(CH347 双串口, 数据走 A 口=COM10),
# 不是协议文档里写的 460800。460800 下解出来全是乱码(无 5A A5 帧头)。
SERIAL_BAUD = 921600

# 四元数帧协议
_FRAME_HEADER = b"\x5a\xa5"
_FRAME_LEN = 29

# Outgoing angle-only debug command. Keep in sync with the controller parser.
# The fire byte is deliberately fixed at 0x00 in this vision build.
_COMMAND_HEADER = b"\xa5\x5a"
_COMMAND_TAIL = b"\x0d\x0a"
_COMMAND_ANGLE_SCALE = 10000.0  # radians -> signed int16
_COMMAND_STRUCT = "<BhhI"   # fire(0/1), yaw_delta, pitch_delta, ms_since_app_start


def _crc_table():
    t = []
    for i in range(256):
        c = i << 8
        for _ in range(8):
            c = ((c << 1) ^ 0x1021) & 0xFFFF if c & 0x8000 else (c << 1) & 0xFFFF
        t.append(c)
    return t


_CRC = _crc_table()


def crc16(data):
    """CRC-16/CCITT-FALSE: 多项式 0x1021, 初值 0xFFFF, 不反射, 不异或。"""
    crc = 0xFFFF
    for b in data:
        crc = ((crc << 8) & 0xFFFF) ^ _CRC[((crc >> 8) ^ b) & 0xFF]
    return crc


def build_angle_command(yaw_delta_rad, pitch_delta_rad, timestamp_ms, fire=False):
    """Build an angle frame. fire=0x01 表示锁定+允许射击(电平), 否则 0x00。

    Layout: A5 5A | fire(B) | yaw_i16 | pitch_i16 | time_u32_ms | CRC16_LE | 0D 0A
    CRC is CRC-16/CCITT-FALSE over header and payload, excluding CRC and tail.
    """
    yaw_scaled = int(round(float(yaw_delta_rad) * _COMMAND_ANGLE_SCALE))
    pitch_scaled = int(round(float(pitch_delta_rad) * _COMMAND_ANGLE_SCALE))
    if not (-32768 <= yaw_scaled <= 32767 and -32768 <= pitch_scaled <= 32767):
        raise ValueError("Angle delta exceeds signed int16 range")
    timestamp_ms = int(timestamp_ms) & 0xFFFFFFFF
    fire_byte = 0x01 if fire else 0x00
    payload = _COMMAND_HEADER + struct.pack(
        _COMMAND_STRUCT, fire_byte, yaw_scaled, pitch_scaled, timestamp_ms
    )
    checksum = crc16(payload)
    return payload + struct.pack("<H", checksum) + _COMMAND_TAIL


def quat_to_R(q):
    """单位四元数 [w,x,y,z] -> 3x3 旋转矩阵 R_chip2ref。"""
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q)
    if n < 1e-12:
        return np.eye(3)
    w, x, y, z = q / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


class ImuReceiver:
    """BMI088 四元数实时接收器(线程安全, 只在主线程 poll)。"""

    def __init__(self, port=SERIAL_PORT, baud=SERIAL_BAUD):
        self.port = port
        self.baud = baud
        self._serial = None
        self._rx_buf = bytearray()
        self._latest_quat = None      # [w,x,y,z]
        self._latest_ref_id = None
        self._latest_flags = 0
        self._last_rx_local = None    # 视觉本地接收时刻(判活用)
        self._prev_ref_id = None      # 检测 ref_id 变化(姿态参考重建)
        self.good_frames = 0
        self.bad_crc = 0
        self._open()

    def _open(self):
        try:
            import serial
        except ImportError:
            print("[IMU] 缺少 pyserial, 请 pip install pyserial。将以「无 IMU」模式运行。")
            return
        try:
            self._serial = serial.Serial(
                port=self.port, baudrate=self.baud, timeout=0.05,
                bytesize=serial.EIGHTBITS, parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
            )
            self._serial.reset_input_buffer()
            print("[IMU] 已打开 %s @ %d 8N1" % (self.port, self.baud))
        except Exception as exc:
            print("[IMU] 打开 %s 失败: %s (将以「无 IMU」模式运行)" % (self.port, exc))
            self._serial = None

    @property
    def available(self):
        return self._serial is not None

    def poll(self):
        """非阻塞读串口字节并解析, 更新最新四元数缓存。每帧调用一次即可。"""
        if self._serial is None:
            return
        try:
            # 一次读尽当前缓冲的全部字节(in_waiting), 避免高波特率下残留
            n = self._serial.in_waiting
            if n <= 0:
                return
            chunk = self._serial.read(n)
        except (OSError, ValueError):
            return
        if not chunk:
            return
        self._rx_buf.extend(chunk)
        while len(self._rx_buf) >= _FRAME_LEN:
            idx = self._rx_buf.find(_FRAME_HEADER)
            if idx < 0:
                self._rx_buf = self._rx_buf[-1:]
                return
            if idx > 0:
                del self._rx_buf[:idx]
            if len(self._rx_buf) < _FRAME_LEN:
                return
            frame = bytes(self._rx_buf[:_FRAME_LEN])
            # 两套布局(固件改过帧格式), 用尾部 0D 0A 区分:
            #   新: 5A A5 | seq | t_us(4) | q(16) | ref_id | flags | CRC16 | 0D 0A
            #       seq=[2] t_us=[3:7] q=[7:23] ref=[23] flags=[24] crc=[25:27] over [:25]
            #   旧: 5A A5 | 0x1018 | seq | t_us(4) | q(16) | ref_id | flags | CRC16
            #       seq=[4] t_us=[5:9] q=[9:25] ref=[25] flags=[26] crc=[27:29] over [:27]
            if frame[27:29] == b"\x0d\x0a":
                body, crc_off = 25, 25
                q_off, ref_off, flags_off = 7, 23, 24
            else:
                body, crc_off = 27, 27
                q_off, ref_off, flags_off = 9, 25, 26
            if crc16(frame[:body]) != int.from_bytes(frame[crc_off:crc_off + 2], "little"):
                self.bad_crc += 1
                del self._rx_buf[:1]
                continue
            qw, qx, qy, qz = struct.unpack_from("<4f", frame, q_off)
            ref_id = frame[ref_off]
            flags = frame[flags_off]
            q = np.array([qw, qx, qy, qz], dtype=np.float64)
            if (flags & 0x01) and np.isfinite(q).all():
                self._latest_quat = q
                self._latest_flags = flags
                self._latest_ref_id = ref_id
                self._last_rx_local = time.perf_counter()
            self.good_frames += 1
            del self._rx_buf[:_FRAME_LEN]

    def read_quaternion(self):
        """返回 (q[4] wxyz, ref_id, flags)。无有效帧返回 (None, None, 0)。"""
        self.poll()
        if self._latest_quat is None:
            return None, None, 0
        return self._latest_quat, self._latest_ref_id, self._latest_flags

    def send_angle_delta(self, yaw_delta_rad, pitch_delta_rad, timestamp_ms, fire=False):
        """Send angle increments on the same full-duplex serial handle.

        fire=0x01 表示锁定+允许射击(电平语义), 由调用方经 fire_decision 裁决后传入。
        """
        if self._serial is None:
            return False
        frame = build_angle_command(yaw_delta_rad, pitch_delta_rad, timestamp_ms, fire)
        try:
            written = self._serial.write(frame)
            return written == len(frame)
        except (OSError, ValueError) as exc:
            print("[SERIAL TX] angle frame failed: %s" % exc)
            return False

    def is_fresh(self, max_age_s=0.1):
        """数据是否新鲜(最近有效帧在 max_age_s 内)。"""
        if self._last_rx_local is None:
            return False
        return (time.perf_counter() - self._last_rx_local) < max_age_s

    def ref_id_changed(self):
        """姿态参考是否刚重建过(ref_id 变化)。调用后重置内部标记。"""
        if self._prev_ref_id is None:
            self._prev_ref_id = self._latest_ref_id
            return False
        changed = self._latest_ref_id != self._prev_ref_id
        self._prev_ref_id = self._latest_ref_id
        return changed
