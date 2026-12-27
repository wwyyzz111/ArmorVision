#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""拟合瞄准竖直补偿曲线并导出 aim_comp.json。

数据文件 CSV 每行:  distance_m, height_cm[, applied_comp_cm]
  distance_m        炮口→装甲板距离 (m)
  height_cm         观测落点高度 (cm): 相对装甲中心水平面, + = 偏高
  applied_comp_cm   (可选) 测量时程序已把瞄准点抬高的量 (cm, + = 抬高)
                    填写时: 原始落点高度 = height_cm - applied_comp_cm
                    (用于“补偿开着测到的残差”直接录入)
拟合: f(d) = a3*d^3 + a2*d^2 + a1*d + a0  [cm] (最小二乘, 最多三次)
主程序查表: 瞄准点抬高 = sign * (-f(d_muzzle)) / 100  [m]
只依赖 Python 标准库，可在 Jetson 上直接运行。
"""
import argparse
import json
import math
import os
import sys
import tempfile
import time


def polyfit_ls(xs, ys, deg):
    """最小二乘多项式拟合，返回低次到高次的系数 [a0, a1, ..., adeg]."""
    n = deg + 1
    A = [[0.0] * n for _ in range(n)]
    b = [0.0] * n
    for x, y in zip(xs, ys):
        pw = [1.0]
        for _ in range(2 * deg):
            pw.append(pw[-1] * x)
        for i in range(n):
            b[i] += pw[i] * y
            for j in range(n):
                A[i][j] += pw[i + j]
    # 高斯消元（部分主元）
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(A[r][col]))
        if abs(A[piv][col]) < 1e-12:
            raise ValueError("normal equations singular (数据点太少或距离重复)")
        if piv != col:
            A[col], A[piv] = A[piv], A[col]
            b[col], b[piv] = b[piv], b[col]
        for r in range(col + 1, n):
            f = A[r][col] / A[col][col]
            for c in range(col, n):
                A[r][c] -= f * A[col][c]
            b[r] -= f * b[col]
    coef = [0.0] * n
    for r in range(n - 1, -1, -1):
        s = b[r] - sum(A[r][c] * coef[c] for c in range(r + 1, n))
        coef[r] = s / A[r][r]
    return coef


def read_points(path):
    pts = []
    with open(path, "r", encoding="utf-8-sig") as f:
        for ln, line in enumerate(f, 1):
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = [p.strip() for p in s.split(",")]
            if len(parts) == 1:
                parts = s.split()
            if len(parts) < 2:
                raise ValueError("第 %d 行格式不对: %s" % (ln, line.rstrip()))
            d = float(parts[0])
            h = float(parts[1])
            applied = float(parts[2]) if len(parts) >= 3 and parts[2] != "" else 0.0
            raw = h - applied
            pts.append((d, raw, h, applied))
    if not pts:
        raise ValueError("数据文件里没有有效点")
    return pts


def main(argv=None):
    ap = argparse.ArgumentParser(description="拟合落点竖直补偿并导出 aim_comp.json")
    ap.add_argument("--data", default="cpp/config/aim_comp_points.csv")
    ap.add_argument("--out", default="cpp/config/aim_comp.json")
    ap.add_argument("--range-offset-m", type=float, default=0.0,
                    help="枪口前伸量: 查表 d = EKF距离 - 该值 (默认 0; 2026-12-27 改)")
    ap.add_argument("--sign", type=int, default=1, choices=(1, -1),
                    help="+1: 数据里 + = 落点偏高(需压低瞄准); -1 则相反")
    ap.add_argument("--enabled", type=int, default=0, choices=(0, 1),
                    help="是否启用补偿表 (默认 0; 2026-12-27 按用户要求关闭, 可用 --enabled 1 打开)")
    ap.add_argument("--degree", type=int, default=3, help="拟合阶数 (最多 3, 主程序按三次式求值)")
    ap.add_argument("--d-lo", type=float, default=None)
    ap.add_argument("--d-hi", type=float, default=None)
    args = ap.parse_args(argv)

    pts = read_points(args.data)
    xs = sorted(p[0] for p in pts)
    # 按距离排序（同距离多点保留）
    pts.sort(key=lambda p: p[0])
    ds = [p[0] for p in pts]
    ys = [p[1] for p in pts]

    deg = max(1, min(args.degree, 3, len(ds) - 1))
    coef = polyfit_ls(ds, ys, deg)   # low -> high
    coef = coef + [0.0] * (4 - len(coef))   # 补到 a0..a3

    def f(x):
        return ((coef[3] * x + coef[2]) * x + coef[1]) * x + coef[0]

    pred = [f(x) for x in ds]
    err = [p - y for p, y in zip(pred, ys)]
    max_err = max(abs(e) for e in err)
    mean_y = sum(ys) / len(ys)
    ss_tot = sum((y - mean_y) ** 2 for y in ys)
    ss_res = sum(e * e for e in err)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    d_lo = args.d_lo if args.d_lo is not None else min(ds)
    d_hi = args.d_hi if args.d_hi is not None else max(ds)
    if d_hi <= d_lo:
        raise ValueError("d_hi 必须大于 d_lo")

    obj = {
        "version": 1,
        "fit_degree": deg,
        "a3": coef[3], "a2": coef[2], "a1": coef[1], "a0": coef[0],
        "d_lo": d_lo, "d_hi": d_hi,
        "range_offset_m": args.range_offset_m,
        "sign": args.sign,
        "enabled": args.enabled,
        "r2": r2,
        "max_err_cm": max_err,
        "n_points": len(ds),
        "source_data": os.path.basename(args.data),
        "fitted_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="aim_comp_", suffix=".json", dir=os.path.dirname(out))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fo:
            json.dump(obj, fo, ensure_ascii=False, indent=2)
            fo.write("\n")
        os.replace(tmp, out)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)

    print("[fit] f(d) = %.6f*d^3 + %.6f*d^2 + %.6f*d + %.6f  [cm]" %
          (coef[3], coef[2], coef[1], coef[0]))
    print("[fit] n=%d deg=%d R2=%.5f max_err=%.3fcm d=[%.2f, %.2f] -> %s" %
          (len(ds), deg, r2, max_err, d_lo, d_hi, out))
    for x, raw, h, ap, p in zip(ds, ys, [p[2] for p in pts], [p[3] for p in pts], pred):
        print("  d=%.2f raw=%.2f cm (obs=%.2f, applied=%.2f) -> fit=%.2f (err=%+.2f)" %
              (x, raw, h, ap, p, p - raw))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        sys.stderr.write("[fit] ERROR: %s\n" % e)
        sys.exit(1)
