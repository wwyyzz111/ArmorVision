# -*- coding: utf-8 -*-
import json
import pathlib
import re
import struct
import sys
from datetime import datetime
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
FRAME_LEN = 29
HEADER = b'\x5a\xa5'


"""BMI088 离线标定, 计算 R_ref2vehicle 并写入 R_ref2vehicle_config.json"""


# ————————————————————————————————————— 协议 —————————————————————————————————————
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
    """CRC-16/CCITT-FALSE: 多项式 0x1021, 初值 0xFFFF, 不反射, 不异或"""
    crc = 0xFFFF
    for b in data:
        crc = ((crc << 8) & 0xFFFF) ^ _CRC[((crc >> 8) ^ b) & 0xFF]
    return crc

def deframe(buf):
    """扫出全部合法帧, CRC 不过的直接丢弃。返回 quat[N,4] (wxyz)"""
    quat, i, n = [], 0, len(buf)
    while True:
        j = buf.find(HEADER, i)
        if j < 0 or j + FRAME_LEN > n:
            break
        if crc16(buf[j:j + 27]) != int.from_bytes(buf[j + 27:j + 29], 'little'):
            i = j + 1
            continue
        quat.append(struct.unpack_from('<4f', buf, j + 9))
        i = j + FRAME_LEN
    quat = np.array(quat, np.float64).reshape(-1, 4)
    keep = np.isfinite(quat).all(1)
    return quat[keep]


# ————————————————————————————————————— 数学 —————————————————————————————————————
def quat_to_R(q):
    """wxyz -> 旋转矩阵. 输入 (N,4), 输出 (N,3,3), 按 R_chip2ref 理解"""
    q = np.asarray(q, np.float64)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], axis=1).reshape(-1, 3, 3)

def mean_quat(q):
    """四元数平均. q 与 -q 是同一旋转, 先统一符号再平均, 否则会互相抵消"""
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    q = np.where((q @ q[0])[:, None] < 0, -q, q)
    m = q.mean(axis=0)
    return m / np.linalg.norm(m)

def rel_angle(A, B):
    """逐对旋转夹角(度), A[i] 与 B[i]。"""
    tr = np.einsum('nij,nij->n', A, B)
    return np.degrees(np.arccos(np.clip((tr - 1) * 0.5, -1.0, 1.0)))

def still_frames(step, thr):
    """从第 0 帧开始、相邻帧转角都 <= thr 的连续静止帧数"""
    bad = step > thr
    return int(np.argmax(bad)) + 1 if bad.any() else len(step) + 1

def Rz(deg):
    t = np.radians(deg)
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

def _dump(cfg, path):
    """写 JSON. 默认 indent=2 会把 3x3 摊成 15 行, 压成一行一个矩阵便于核对"""
    txt = json.dumps(cfg, indent=2, ensure_ascii=False)
    txt = re.sub(r'\[\s+([-\d.eE+]+(?:\s*,\s*[-\d.eE+]+)+)\s+\]',
                 lambda m: '[' + ' '.join(m.group(1).split()) + ']', txt)
    pathlib.Path(path).write_text(txt + '\n', encoding='utf-8')


# ————————————————————————————————————— 主流程 —————————————————————————————————————
def main():
    quat = deframe(pathlib.Path(sys.argv[1]).read_bytes())
    if len(quat) < 200:
        raise SystemExit(1)

    R = quat_to_R(quat)
    n = still_frames(rel_angle(R[:-1], R[1:]), 0.05)
    if n < 200:
        raise SystemExit(1)

    R_rest = quat_to_R(mean_quat(quat[:n])[None])[0]
    if float(rel_angle(np.broadcast_to(R_rest, R[:n].shape), R[:n]).max()) > 1.0:
        raise SystemExit(1)

    psi0 = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    C = Rz(psi0) @ R_rest.T
    _dump({
        'calibrated': True,
        'created': datetime.now().astimezone().isoformat(timespec='seconds'),
        'R_rest': [[round(v, 9) for v in r] for r in R_rest],
        'R_ref2vehicle': [[round(v, 9) for v in r] for r in C],
    }, HERE / 'R_ref2vehicle_config.json')


if __name__ == '__main__':
    main()