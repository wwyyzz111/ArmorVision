#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
debug_serial_tx.py —— 固定帧串口发送调试脚本（视觉 -> 主控 角度帧）

用途
----
向 C 板发送 **固定不变** 的一帧，帧格式和波特率与 main.py / armor_vision 完全一致：
用来区分 "Jetson 这台机器/这个串口发出去的字节就不对" 还是 "只有识别脚本发的帧不对"。

协议（15 字节）：
    A5 5A | fire(1) | yaw_i16 | pitch_i16 | t_ms_u32 | CRC16 | 0D 0A
    - yaw / pitch: int16 小端 = round(弧度 * 10000)
    - t_ms: uint32 小端
    - CRC16: CRC-16/CCITT-FALSE (0x1021, 初值 0xFFFF, 不反射, 不异或)
             对帧头+payload 共 11 字节，小端存放
    - 帧尾 0D 0A

用法（先在 Jetson 上停掉占用串口的程序）：
    # 看默认帧长什么样（不打开串口）
    python3 debug_serial_tx.py --hex

    # 以 921600 每 40ms 发一帧（默认固定帧：fire=0 yaw=0 pitch=0 t=0）
    python3 debug_serial_tx.py --port /dev/ttyTHS0 --baud 921600

    # 只发 100 帧就退出
    python3 debug_serial_tx.py --count 100

    # 改成别的固定值（弧度 / ms）
    python3 debug_serial_tx.py --yaw 0.01 --pitch -0.005 --t-ms 1234 --fire 1

    # 换波特率 / 换端口（例如 PC 上的 CH347）
    python3 debug_serial_tx.py --port COM4 --baud 921600

注意：armor_vision / main.py 正在跑时会独占串口，请先停掉它们。
"""

import argparse
import struct
import sys
import time

FRAME_HEADER = b"\xa5\x5a"
FRAME_TAIL = b"\x0d\x0a"
ANGLE_SCALE = 10000.0


def crc16(data: bytes) -> int:
    """CRC-16/CCITT-FALSE: 多项式 0x1021, 初值 0xFFFF, 不反射, 不异或。"""
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if (crc & 0x8000) else (crc << 1) & 0xFFFF
    return crc


def build_frame(yaw_rad: float = 0.0, pitch_rad: float = 0.0,
                t_ms: int = 0, fire: int = 0) -> bytes:
    """组一帧视觉->主控的角度帧（15 字节）。"""
    yaw_scaled = int(round(float(yaw_rad) * ANGLE_SCALE))
    pitch_scaled = int(round(float(pitch_rad) * ANGLE_SCALE))
    if not (-32768 <= yaw_scaled <= 32767 and -32768 <= pitch_scaled <= 32767):
        raise ValueError("yaw/pitch 超出 int16 范围 (±3.2767 rad)")
    payload = FRAME_HEADER + struct.pack(
        "<BhhI", 1 if fire else 0, yaw_scaled, pitch_scaled, int(t_ms) & 0xFFFFFFFF
    )
    return payload + struct.pack("<H", crc16(payload)) + FRAME_TAIL


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="向 C 板发送固定不变的角度帧（视觉->主控协议 15 字节），用于串口 debug",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--port", default="/dev/ttyTHS0",
                    help="串口设备（默认 /dev/ttyTHS0；Windows 用 COMx）")
    ap.add_argument("--baud", type=int, default=921600, help="波特率（默认 921600）")
    ap.add_argument("--period", type=float, default=0.04,
                    help="发送间隔秒（默认 0.04s = 25Hz，与识别循环帧率相当）")
    ap.add_argument("--count", type=int, default=0,
                    help="发送帧数，0 = 一直发（默认 0）")
    ap.add_argument("--yaw", type=float, default=0.0, help="固定 yaw（弧度，默认 0）")
    ap.add_argument("--pitch", type=float, default=0.0, help="固定 pitch（弧度，默认 0）")
    ap.add_argument("--t-ms", type=int, default=0, help="固定 t_ms（默认 0）")
    ap.add_argument("--fire", type=int, default=0, choices=(0, 1), help="固定 fire 位（默认 0）")
    ap.add_argument("--hex", action="store_true",
                    help="只打印将要发送的帧（十六进制）然后退出，不打开串口")
    ap.add_argument("--quiet", action="store_true", help="不逐帧打印")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    frame = build_frame(args.yaw, args.pitch, args.t_ms, args.fire)
    print("[debug-tx] 固定帧 (%d 字节): %s" % (len(frame), frame.hex(" ")), flush=True)
    print("[debug-tx]   fire=%d yaw=%.1f mrad pitch=%.1f mrad t_ms=%d crc=0x%04x"
          % (args.fire, args.yaw * 1000, args.pitch * 1000, args.t_ms,
             int.from_bytes(frame[11:13], "little")), flush=True)
    print("[debug-tx]   port=%s baud=%d period=%.3fs count=%s"
          % (args.port, args.baud, args.period, args.count or "∞"), flush=True)

    if args.hex:
        return 0

    try:
        import serial
    except ImportError:
        print("[debug-tx] 缺少 pyserial：pip install pyserial", file=sys.stderr)
        return 2

    try:
        ser = serial.Serial(
            args.port, args.baud, timeout=0.05,
            bytesize=serial.EIGHTBITS, parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            rtscts=False, dsrdtr=False, xonxoff=False,   # 明确关流控
        )
    except Exception as exc:  # noqa: BLE001
        print("[debug-tx] 打不开 %s: %s" % (args.port, exc), file=sys.stderr)
        return 1

    sent = 0
    t0 = time.time()
    try:
        next_t = time.monotonic()
        while args.count == 0 or sent < args.count:
            n = ser.write(frame)
            sent += 1
            if not args.quiet:
                print("[debug-tx] #%d wrote %d bytes @%.3fs  %s"
                      % (sent, n, time.time() - t0, frame.hex(" ")), flush=True)
            next_t += args.period
            delay = next_t - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_t = time.monotonic()   # 落后了就重新对齐
    except KeyboardInterrupt:
        pass
    finally:
        elapsed = max(1e-9, time.time() - t0)
        print("\n[debug-tx] 共发送 %d 帧, 用时 %.2fs (%.1f 帧/s, 应约 %.1f 帧/s)"
              % (sent, elapsed, sent / elapsed, 1.0 / args.period), flush=True)
        try:
            ser.close()
        except Exception:  # noqa: BLE001
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
