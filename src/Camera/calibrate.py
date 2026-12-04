# -*- coding: utf-8 -*-
import json
import pathlib
import re
import sys
from datetime import datetime
import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


"""相机内参标定: 采集棋盘格图像 -> 计算内参和畸变系数 -> 写入 distortionCoeffs_cameraMatrix_config.json

>> 无参数传入, 输[标定执行脚本路径]: 
   打开海康相机, 移动棋盘格, 空格采集, ESC 开始计算

   有参数传入, 输[标定执行脚本路径 图片文件夹路径]: 
   直接读图片文件夹里的图片计算
"""


# ————————————————————————————————————— 参数 —————————————————————————————————————
# 棋盘格内角点个数(列, 行), 不含最外圈白边
PATTERN_SIZE = (15, 15)

# 方格边长(毫米)
SQUARE_SIZE_MM = 9

# 采集图像存放的位置
CAPTURE_DIR = pathlib.Path(r'D:\CvLearning\RobotMaster\src\Camera\capture')

# 至少需要多少张找到角点的图像
MIN_IMAGE_COUNT = 10

# 是否固定 k3 = 0
# 张数少, 棋盘格又只占画面中间时, k3 会解出一个很大的数(几十甚至上百)
# 反而把画面边缘拉得更歪, 这种情况固定成 0 更稳
FIX_K3 = True

# 显示
WINDOW_NAME = 'calibrate'
DISPLAY_WIDTH = 960
DISPLAY_HEIGHT = 720
FONT_SCALE = 0.7


# ————————————————————————————————————— 角点 —————————————————————————————————————
# 亚像素细化的迭代条件
_SUBPIX = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)

# 对比度增强
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

# 找角点时把图缩到多少倍
# 15x15 有 225 个角点, 全分辨率找一次要 0.9 秒(认不出时最坏 7 秒);
# 缩一半只要 0.13 秒, 命中率几乎不变, 找到后再回原图上做亚像素细化
DETECT_SCALE = 0.5


def _detect(gray, scale):
    """在缩小 scale 倍的图上找角点, 返回原图尺度下的亚像素角点, 找不到返回 None"""
    image = gray
    if scale != 1.0:
        image = cv2.resize(
            gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
        )

    found, corners = cv2.findChessboardCorners(
        image,
        PATTERN_SIZE,
        flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE,
    )
    if not found:
        return None

    corners = corners / scale
    return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), _SUBPIX)


def find_corners(gray):
    """
    找棋盘格内角点
    先按原图找, 认不出就提一次对比度再找(暗光或反差低的情况)
    """
    corners = _detect(gray, DETECT_SCALE)
    if corners is not None:
        return corners
    return _detect(_CLAHE.apply(gray), DETECT_SCALE)


def object_points():
    """
    棋盘格角点在格板自身坐标系中的坐标(单位: 米)
    *必须是 float32, cv2.calibrateCamera 要求 Point3f*
    """
    columns, rows = PATTERN_SIZE
    grid = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2).astype(np.float32)
    points = np.zeros((columns * rows, 3), dtype=np.float32)
    points[:, :2] = grid * SQUARE_SIZE_MM / 1000.0
    return points


# ————————————————————————————————————— 标定 —————————————————————————————————————
def calibrate(gray_images):
    """
    标定内参
    返回 (camera_matrix, distortion_coeffs), 失败返回 None
    """
    board = object_points()
    board_points, image_points = [], []

    for gray in gray_images:
        corners = find_corners(gray)
        if corners is None:
            continue
        board_points.append(board)
        image_points.append(corners)

    if len(image_points) < MIN_IMAGE_COUNT:
        return None

    height, width = gray_images[0].shape[:2]
    _, camera_matrix, distortion, _, _ = cv2.calibrateCamera(
        board_points,
        image_points,
        (width, height),
        None,
        None,
        flags=cv2.CALIB_FIX_K3 if FIX_K3 else 0,
    )

    return camera_matrix, np.asarray(distortion).ravel()


# ————————————————————————————————————— 采集 —————————————————————————————————————
def collect_from_camera():
    """
    按空格采集含棋盘格的帧, 按 ESC 结束

    默认只显示实时画面, 不每帧找角点:
    15x15 的棋盘格找一次要 0.7 秒左右, 每帧都找会把预览卡到 1 帧/秒,
    连按键都像没反应。改成按下空格的那一刻才找一次
    """
    from HikCamera import HikCamera

    images = []
    CAPTURE_DIR.mkdir(exist_ok=True)

    # 清掉上一次采的图, 否则新采集会盖掉前几张, 剩下的旧图还会被文件夹模式读进来
    for old in CAPTURE_DIR.glob('frame_*.png'):
        old.unlink()

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, DISPLAY_WIDTH, DISPLAY_HEIGHT)

    # 上一次采集的结果, 一直显示到下一次按空格
    message, color = '', (255, 255, 255)

    camera = HikCamera()
    camera.open()
    try:
        while True:
            frame, _ = camera.read()
            if frame is None:
                continue

            if message:
                cv2.putText(
                    frame, message, (12, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, color, 2, cv2.LINE_AA,
                )
            cv2.putText(
                frame, f'SPACE capture   ESC calibrate   {len(images)}', (12, 66),
                cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, (255, 255, 255), 2, cv2.LINE_AA,
            )
            cv2.imshow(WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            if key != 32:
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners = find_corners(gray)
            if corners is None:
                message, color = 'NOT FOUND', (0, 0, 255)
                continue

            cv2.imwrite(
                str(CAPTURE_DIR / f'frame_{len(images):03d}.png'),
                gray,
            )
            images.append(gray)

            # 把角点画出来停 0.2 秒, 让人看清这一次认到的位置对不对
            cv2.drawChessboardCorners(frame, PATTERN_SIZE, corners, True)
            cv2.imshow(WINDOW_NAME, frame)
            cv2.waitKey(200)
            message, color = 'SAVED', (0, 255, 0)
    finally:
        camera.close()
        cv2.destroyAllWindows()

    return images


def collect_from_folder(folder):
    """读文件夹里的图片, 只收 png"""
    images = []
    for path in sorted(pathlib.Path(folder).glob('*.png')):
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is not None:
            images.append(image)
    return images


# ————————————————————————————————————— 输出 —————————————————————————————————————
def _dump(cfg, path):
    """写 JSON. 默认 indent=2 会把 3x3 摊成 15 行, 压成一行一个矩阵便于核对"""
    txt = json.dumps(cfg, indent=2, ensure_ascii=False)
    txt = re.sub(
        r'\[\s+([-\d.eE+]+(?:\s*,\s*[-\d.eE+]+)+)\s+\]',
        lambda m: '[' + ' '.join(m.group(1).split()) + ']',
        txt,
    )
    pathlib.Path(path).write_text(txt + '\n', encoding='utf-8')


# ————————————————————————————————————— 主流程 —————————————————————————————————————
def main():
    if len(sys.argv) > 1:
        images = collect_from_folder(sys.argv[1])
    else:
        images = collect_from_camera()

    result = calibrate(images)
    if result is None:
        raise SystemExit(1)

    camera_matrix, distortion = result
    _dump(
        {
            'calibrated': True,
            'created': datetime.now().astimezone().isoformat(timespec='seconds'),
            'camera_matrix': [
                [round(float(v), 6) for v in row]
                for row in camera_matrix
            ],
            'distortion_coeffs': [round(float(v), 6) for v in distortion],
        },
        HERE / 'distortionCoeffs_cameraMatrix_config.json',
    )


if __name__ == '__main__':
    main()
