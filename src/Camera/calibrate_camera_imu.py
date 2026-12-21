#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Solve camera-to-gimbal/IMU hand-eye extrinsics from a captured JSON session.

Expected session convention (column vectors):
    p_camera = R_target_to_camera @ p_target + t_target_to_camera
    p_base   = R_gimbal_to_base @ p_gimbal + t_gimbal_to_base

OpenCV returns camera-to-gimbal R and t. Length units are inherited from
t_target_to_camera; the current collector stores meters.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INTRINSICS = ROOT / "src" / "Camera" / "distortionCoeffs_cameraMatrix_config.json"
DEFAULT_OUTPUT = ROOT / "src" / "Camera" / "camera_imu_extrinsic.json"
MIN_SAMPLES = 12
ROTATION_MATRIX_TOL = 1e-3


METHODS = {
    "tsai": cv2.CALIB_HAND_EYE_TSAI,
    "park": cv2.CALIB_HAND_EYE_PARK,
    "horaud": cv2.CALIB_HAND_EYE_HORAUD,
    "daniilidis": cv2.CALIB_HAND_EYE_DANIILIDIS,
}


def parse_args():
    parser = argparse.ArgumentParser(description="Calibrate camera-to-IMU/gimbal hand-eye extrinsics")
    parser.add_argument("session", type=Path, help="JSON capture session with per-frame board and gimbal poses")
    parser.add_argument("--intrinsics", type=Path, default=DEFAULT_INTRINSICS,
                        help="Camera intrinsic JSON; defaults to this project calibration")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--method", choices=sorted(METHODS), default="park")
    return parser.parse_args()


def rotation_matrix(value, label):
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError(f"{label} must be a finite 3x3 matrix")
    orthogonality_error = np.linalg.norm(matrix.T @ matrix - np.eye(3), ord="fro")
    determinant = np.linalg.det(matrix)
    if orthogonality_error > ROTATION_MATRIX_TOL or abs(determinant - 1.0) > ROTATION_MATRIX_TOL:
        raise ValueError(f"{label} is not a proper rotation (orthogonality={orthogonality_error:.3g}, det={determinant:.6f})")
    return matrix


def vector3(value, label):
    vector = np.asarray(value, dtype=np.float64).reshape(-1)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError(f"{label} must be a finite 3-vector")
    return vector


def load_data(session_path, intrinsics_path):
    session = json.loads(session_path.read_text(encoding="utf-8"))
    intrinsics = json.loads(intrinsics_path.read_text(encoding="utf-8"))
    K_session = np.asarray(session["camera_matrix"], dtype=np.float64)
    D_session = np.asarray(session["distortion_coeffs"], dtype=np.float64).reshape(-1)
    K = np.asarray(intrinsics["camera_matrix"], dtype=np.float64)
    D = np.asarray(intrinsics["distortion_coeffs"], dtype=np.float64).reshape(-1)
    if K.shape != (3, 3) or K_session.shape != (3, 3):
        raise ValueError("camera_matrix must be 3x3")
    if D.size < 4 or D_session.size < 4:
        raise ValueError("distortion_coeffs must have at least four values")
    if not np.allclose(K_session, K, atol=1e-6) or not np.allclose(D_session, D, atol=1e-6):
        raise ValueError("Session intrinsics do not match the selected intrinsics file")

    captures = session.get("captures", [])
    if len(captures) < MIN_SAMPLES:
        raise ValueError(f"Need at least {MIN_SAMPLES} valid captures; got {len(captures)}")

    g2b_R, g2b_t, t2c_R, t2c_t, timestamps = [], [], [], [], []
    for index, capture in enumerate(captures):
        prefix = f"capture[{index}]"
        g2b_R.append(rotation_matrix(capture["R_g2b"], prefix + ".R_g2b"))
        g2b_t.append(vector3(capture["t_g2b"], prefix + ".t_g2b"))
        t2c_R.append(rotation_matrix(capture["R_t2c"], prefix + ".R_t2c"))
        t2c_t.append(vector3(capture["t_t2c"], prefix + ".t_t2c"))
        timestamps.append(float(capture["ts_host"]))
    timestamps = np.asarray(timestamps)
    if not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0):
        raise ValueError("Capture timestamps must be finite and strictly increasing")
    return session, intrinsics, g2b_R, g2b_t, t2c_R, t2c_t, timestamps


def rotation_distance_deg(first, second):
    delta, _ = cv2.Rodrigues(first @ second.T)
    return float(np.linalg.norm(delta) * 180.0 / np.pi)


def mean_rotation(rotations):
    estimate = rotations[0].copy()
    for _ in range(50):
        errors = [cv2.Rodrigues(rotation @ estimate.T)[0].reshape(3) for rotation in rotations]
        average = np.mean(errors, axis=0)
        if np.linalg.norm(average) < 1e-12:
            break
        update, _ = cv2.Rodrigues(average)
        estimate = update @ estimate
    return estimate


def assess_solution(R_c2g, t_c2g, g2b_R, g2b_t, t2c_R, t2c_t):
    # Fixed target pose recovered independently from every camera/IMU sample.
    target_base_R = [g @ R_c2g @ target_cam for g, target_cam in zip(g2b_R, t2c_R)]
    target_base_t = [g @ (R_c2g @ target_cam_t + t_c2g) + g_t
                     for g, target_cam_t, g_t in zip(g2b_R, t2c_t, g2b_t)]
    center_t = np.median(np.asarray(target_base_t), axis=0)
    center_R = mean_rotation(target_base_R)
    position_errors_mm = np.linalg.norm(np.asarray(target_base_t) - center_t, axis=1) * 1000.0
    rotation_errors_deg = np.asarray([
        rotation_distance_deg(rotation, center_R) for rotation in target_base_R
    ])
    return center_R, center_t, position_errors_mm, rotation_errors_deg


def calibrate(g2b_R, g2b_t, t2c_R, t2c_t, method):
    R_c2g, t_c2g = cv2.calibrateHandEye(
        g2b_R, g2b_t, t2c_R, t2c_t, method=METHODS[method]
    )
    return rotation_matrix(R_c2g, "R_camera_to_gimbal"), vector3(t_c2g, "t_camera_to_gimbal")


def leave_one_out(g2b_R, g2b_t, t2c_R, t2c_t, method, R_full, t_full):
    angle_errors, translation_errors = [], []
    indices = range(len(g2b_R))
    for omitted in indices:
        kept = [i for i in indices if i != omitted]
        R, t = calibrate(
            [g2b_R[i] for i in kept], [g2b_t[i] for i in kept],
            [t2c_R[i] for i in kept], [t2c_t[i] for i in kept], method,
        )
        angle_errors.append(rotation_distance_deg(R, R_full))
        translation_errors.append(np.linalg.norm((t - t_full) * 1000.0))
    return np.asarray(angle_errors), np.asarray(translation_errors)


def main():
    args = parse_args()
    session, intrinsics, g2b_R, g2b_t, t2c_R, t2c_t, timestamps = load_data(
        args.session, args.intrinsics
    )
    motion_vectors = [cv2.Rodrigues(R @ g2b_R[0].T)[0].reshape(3) for R in g2b_R]
    motion_singular_values = np.linalg.svd(
        np.asarray(motion_vectors) - np.mean(motion_vectors, axis=0), compute_uv=False
    )
    if motion_singular_values[0] < 1e-4 or motion_singular_values[1] / motion_singular_values[0] < 0.03:
        raise ValueError("Gimbal rotation coverage is nearly single-axis; collect varied yaw and pitch poses")

    candidates = {}
    print(f"Captures: {len(g2b_R)} | method requested: {args.method}")
    print(f"Rotation coverage singular values: {np.round(motion_singular_values, 4)}")
    for name in METHODS:
        try:
            R, t = calibrate(g2b_R, g2b_t, t2c_R, t2c_t, name)
            _, _, pe, re = assess_solution(R, t, g2b_R, g2b_t, t2c_R, t2c_t)
            candidates[name] = (R, t, pe, re)
            print(f"{name:10s} t(mm)={np.round(t * 1000, 2)}  "
                  f"board position RMS={np.sqrt(np.mean(pe**2)):.2f} mm, "
                  f"rotation RMS={np.sqrt(np.mean(re**2)):.3f} deg")
        except (cv2.error, ValueError) as exc:
            print(f"{name:10s} unavailable: {exc}")

    if args.method not in candidates:
        raise RuntimeError(f"Requested method {args.method} did not produce a solution")
    R, t, position_errors, rotation_errors = candidates[args.method]
    board_rotation, board_translation, _, _ = assess_solution(
        R, t, g2b_R, g2b_t, t2c_R, t2c_t
    )
    loo_angle, loo_translation = leave_one_out(
        g2b_R, g2b_t, t2c_R, t2c_t, args.method, R, t
    )
    print(f"Selected {args.method}: R_camera_to_gimbal=\n{np.array2string(R, precision=9)}")
    print(f"t_camera_to_gimbal_m={np.array2string(t, precision=9)}")
    print(f"Board position residual mm: median={np.median(position_errors):.2f}, "
          f"p95={np.percentile(position_errors, 95):.2f}, max={position_errors.max():.2f}")
    print(f"Board rotation residual deg: median={np.median(rotation_errors):.3f}, "
          f"p95={np.percentile(rotation_errors, 95):.3f}, max={rotation_errors.max():.3f}")
    print(f"Leave-one-out change: rotation max={loo_angle.max():.3f} deg, "
          f"translation max={loo_translation.max():.2f} mm")

    result = {
        "calibrated": True,
        "created_from_session": str(args.session),
        "method": args.method,
        "sample_count": len(g2b_R),
        "camera_frame": "OpenCV camera: right, down, forward",
        "gimbal_frame": "same frame as session R_g2b; must match runtime IMU chip axes",
        "convention": "p_gimbal = R_camera_to_gimbal @ p_camera + t_camera_to_gimbal_m",
        "translation_unit": "meter",
        "R_camera_to_gimbal": R.tolist(),
        "t_camera_to_gimbal_m": t.tolist(),
        "fixed_board_pose_gimbal": {
            "R_target_to_base": board_rotation.tolist(),
            "t_target_to_base_m": board_translation.tolist(),
        },
        "residuals": {
            "board_position_rms_mm": float(np.sqrt(np.mean(position_errors**2))),
            "board_position_median_mm": float(np.median(position_errors)),
            "board_position_p95_mm": float(np.percentile(position_errors, 95)),
            "board_position_max_mm": float(position_errors.max()),
            "board_rotation_rms_deg": float(np.sqrt(np.mean(rotation_errors**2))),
            "board_rotation_p95_deg": float(np.percentile(rotation_errors, 95)),
            "board_rotation_max_deg": float(rotation_errors.max()),
            "leave_one_out_rotation_max_deg": float(loo_angle.max()),
            "leave_one_out_translation_max_mm": float(loo_translation.max()),
        },
        "intrinsics_file": str(args.intrinsics),
        "session_created": session.get("created"),
        "capture_time_span": float(timestamps[-1] - timestamps[0]),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
