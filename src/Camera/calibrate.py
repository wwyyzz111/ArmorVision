# -*- coding: utf-8 -*-
import argparse
import json
import math
import pathlib
import re
import sys
from datetime import datetime
import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
# 注意导入顺序: src/ 下有一份**旧的** HikCamera.py, 它把 MVS SDK 路径写死在
# D:\CvLearning\... 上(那个目录已经不在了), 导入它会直接
# ModuleNotFoundError: MvCameraControl_class.
# 根目录的 HikCamera.py 会自动遍历盘符找 SDK, 所以根目录必须排在 src/ 前面.
sys.path.insert(0, str(HERE.parent))          # ArmorVision/src
sys.path.insert(0, str(HERE.parents[1]))      # ArmorVision/  (优先)


"""相机内参标定: 采集棋盘格图像 -> 计算内参和畸变系数 -> 写入 distortionCoeffs_cameraMatrix_config.json

>> 无参数传入, 输[标定执行脚本路径]: 
   打开海康相机, 移动棋盘格, 空格采集, ESC 开始计算

   有参数传入, 输[标定执行脚本路径 图片文件夹路径]: 
   直接读图片文件夹里的图片计算
"""


# ————————————————————————————————————— 参数 —————————————————————————————————————
# 棋盘格内角点个数(列, 行), 不含最外圈白边
# !! 必须对着实物数一遍: 数的是"黑白交点数", 不是格子数 !!
PATTERN_SIZE = (11, 8)

# 方格边长(毫米)
# !! 必须用卡尺量"5 个格子的总长除以 5", 不要只量一格 !!
# 注意: 这一项填错**不会**影响 f —— 物体点整体缩放等价于场景缩放, f 和畸变完全不变,
# 只有 cv2.calibrateCamera 输出的平移会按比例变(已实测 9/10/11 mm 三种, f 相同到小数第 6 位).
# 但请如实填写: 它是标定记录的一部分, 也用来反查板子有没有拿错.
SQUARE_SIZE_MM = 10

# 采集图像存放的位置(默认在本文件旁边, 换机器不用改; 可用 --save-dir 覆盖)
CAPTURE_DIR = HERE / 'capture'

# 至少需要多少张找到角点的图像
# 10 张解不出可信的畸变(尤其 k1/k2); 20 张起步, 25~40 最好
MIN_IMAGE_COUNT = 20

# 是否固定 k3 = 0. None = 自动: 张数 >= K3_FREE_MIN_VIEWS 就放开, 否则固定.
# 张数少、棋盘格又只占画面中间时, k3 会解出一个很大的数(几十甚至上百),
# 反而把画面边缘拉得更歪, 这种情况固定成 0 更稳.
FIX_K3 = None
K3_FREE_MIN_VIEWS = 20

# 单张视图的 RMS 超过"中位数 × 这个倍数"就当离群点剔除, 重标一次
OUTLIER_RATIO = 2.5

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
def _per_view_rms(board_points, image_points, rvecs, tvecs, K, D):
    """每张视图的重投影 RMS(像素). 用来找离群的那张."""
    out = []
    for bp, ip, rv, tv in zip(board_points, image_points, rvecs, tvecs):
        projected, _ = cv2.projectPoints(bp, rv, tv, K, D)
        err = np.linalg.norm(
            projected.reshape(-1, 2) - ip.reshape(-1, 2), axis=1
        )
        out.append(float(np.sqrt(np.mean(err ** 2))))
    return out


def _solve(board_points, image_points, size):
    """跑一次 calibrateCamera, 返回 (rms, K, D, rvecs, tvecs, flags)"""
    if FIX_K3 is None:
        use_fix = len(board_points) < K3_FREE_MIN_VIEWS
    else:
        use_fix = bool(FIX_K3)
    flags = cv2.CALIB_FIX_K3 if use_fix else 0
    rms, K, D, rvecs, tvecs = cv2.calibrateCamera(
        board_points, image_points, size, None, None, flags=flags,
    )
    return float(rms), K, np.asarray(D).ravel(), rvecs, tvecs, use_fix


def calibrate(gray_images):
    """
    标定内参

    比原来多了三件事:
      1. 保留 cv2 返回的重投影 RMS(原来被丢掉了, 导致质量不可见);
      2. 算每张视图的残差, 明显离群的那张剔除后重标一次;
      3. k3 按张数自动决定固定还是放开.

    返回 dict, 失败返回 None
    """
    board = object_points()
    board_points, image_points, used = [], [], []

    for index, gray in enumerate(gray_images):
        corners = find_corners(gray)
        if corners is None:
            continue
        board_points.append(board)
        image_points.append(corners)
        used.append(index)

    if len(image_points) < MIN_IMAGE_COUNT:
        return {
            'ok': False,
            'reason': '找到角点的图像只有 %d 张 (< %d)' % (
                len(image_points), MIN_IMAGE_COUNT),
            'n_found': len(image_points),
        }

    height, width = gray_images[0].shape[:2]
    size = (width, height)

    rms, K, D, rvecs, tvecs, fixed_k3 = _solve(board_points, image_points, size)
    per_view = _per_view_rms(board_points, image_points, rvecs, tvecs, K, D)
    dropped = None

    # 离群视图剔除: 一张糊了/板子弯了的图会把 f 和 k1 一起拉歪
    if len(per_view) >= MIN_IMAGE_COUNT:
        worst = int(np.argmax(per_view))
        med = float(np.median(per_view))
        if per_view[worst] > OUTLIER_RATIO * med:
            keep = [i for i in range(len(per_view)) if i != worst]
            bp = [board_points[i] for i in keep]
            ip = [image_points[i] for i in keep]
            rms, K, D, rvecs, tvecs, fixed_k3 = _solve(bp, ip, size)
            per_view = _per_view_rms(bp, ip, rvecs, tvecs, K, D)
            dropped = used[worst]
            used = [used[i] for i in keep]

    return {
        'ok': True,
        'camera_matrix': K,
        'distortion': D,
        'rms': rms,
        'per_view': per_view,
        'n_found': len(used),
        'n_input': len(gray_images),
        'dropped_index': dropped,
        'image_size': (width, height),
        'fixed_k3': fixed_k3,
    }


# ————————————————————————————————————— 采集 —————————————————————————————————————
def collect_from_camera(exposure_us=None, gain_db=None):
    """
    按空格采集含棋盘格的帧, 按 ESC 结束

    默认只显示实时画面, 不每帧找角点:
    15x15 的棋盘格找一次要 0.7 秒左右, 每帧都找会把预览卡到 1 帧/秒,
    连按键都像没反应。改成按下空格的那一刻才找一次
    """
    from HikCamera import HikCamera

    images = []
    CAPTURE_DIR.mkdir(parents=True, exist_ok=True)

    # 清掉上一次采的图, 否则新采集会盖掉前几张, 剩下的旧图还会被文件夹模式读进来
    for old in CAPTURE_DIR.glob('frame_*.png'):
        old.unlink()

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, DISPLAY_WIDTH, DISPLAY_HEIGHT)

    # 上一次采集的结果, 一直显示到下一次按空格
    message, color = '', (255, 255, 255)

    camera = HikCamera(exposure_us=exposure_us, gain_db=gain_db)
    camera.open()
    try:
        while True:
            frame, _ = camera.read()
            if frame is None:
                continue

            # 留一份干净的: HUD 文字不能烧进标定图里, 否则板子压到左上角时
            # findChessboardCorners 会被那几个字母干扰
            clean = frame.copy()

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

            gray = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)
            mean = float(gray.mean())
            corners = find_corners(gray)
            if corners is None:
                message, color = 'NOT FOUND', (0, 0, 255)
                continue

            # 太暗/太亮的图角点定位不准, 直接拦下来 —— 这是当初 2.16 px 残差的根源
            if mean < 60 or mean > 190:
                message = 'TOO DARK(%0.f)/BRIGHT — 调光后重拍' % mean
                color = (0, 165, 255)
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
            message, color = 'SAVED (亮度 %.0f)' % mean, (0, 255, 0)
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


# ————————————————————————————————————— 报告 —————————————————————————————————————
def _report(res):
    """把这次标定到底行不行, 当场说清楚"""
    f = float(res['camera_matrix'][0, 0])
    w, h = res['image_size']
    hfov = 2.0 * math.degrees(math.atan(w / 2.0 / f))
    vfov = 2.0 * math.degrees(math.atan(h / 2.0 / f))
    pv = np.asarray(res['per_view'], np.float64)
    rms = res['rms']

    print()
    print('=' * 70)
    print('视图: 输入 %d 张, 找到角点 %d 张%s'
          % (res['n_input'], res['n_found'],
             (', 剔除第 %d 张(残差最大)' % res['dropped_index'])
             if res['dropped_index'] is not None else ''))
    print('k3: %s' % ('固定为 0' if res['fixed_k3'] else '放开参与拟合'))
    print('-' * 70)
    print('重投影 RMS : %.4f px   %s'
          % (rms, '很好' if rms < 0.3 else
             ('可接受' if rms < 0.5 else '偏大 —— 板子不平/有拖影/有错点')))
    print('逐视图 RMS : min %.3f  中位 %.3f  max %.3f'
          % (pv.min(), float(np.median(pv)), pv.max()))
    print('-' * 70)
    print('f  = %.2f px   (fx %.2f / fy %.2f)'
          % (f, res['camera_matrix'][0, 0], res['camera_matrix'][1, 1]))
    print('cy = %.2f, cx = %.2f'
          % (res['camera_matrix'][1, 2], res['camera_matrix'][0, 2]))
    print('视场角: 水平 %.1f°  垂直 %.1f°    (画面 %d x %d)'
          % (hfov, vfov, w, h))
    print('-' * 70)
    d = res['distortion']
    print('畸变: k1 %+.4f  k2 %+.4f  p1 %+.5f  p2 %+.5f  k3 %+.4f'
          % (d[0], d[1], d[2], d[3], d[4] if len(d) > 4 else 0.0))
    if abs(d[0]) > 0.5:
        print('  ! |k1| > 0.5: 要么是鱼眼级广角, 要么标定没收敛 —— 先查视场角对不对')
    if abs(d[0]) > 0.3 and hfov < 35.0:
        print('  ! 视场只有 %.0f° 却解出 k1=%.2f, 这两个数自相矛盾' % (hfov, d[0]))
    print('=' * 70)
    print('下一步请务必做:')
    print('  1) python imu_quat/fov_check.py --dist 3.00 --size 1.00  交叉验证 f')
    print('  2) live_cam.py 按 g 看去畸变: 直边必须还是直的')
    print('  3) main.py 会自动读这个 json(读不到才用硬编码兜底)')
    print()


def _payload(res):
    d = res['distortion']
    w, h = res['image_size']
    return {
        'calibrated': True,
        'created': datetime.now().astimezone().isoformat(timespec='seconds'),
        'image_size': [w, h],
        'board': {
            'pattern': list(PATTERN_SIZE),
            'square_size_mm': float(SQUARE_SIZE_MM),
        },
        'n_input': res['n_input'],
        'n_views': res['n_found'],
        'dropped_view': res['dropped_index'],
        'rms_px': round(float(res['rms']), 6),
        'per_view_rms_px': [round(float(v), 6) for v in res['per_view']],
        'flags': 'CALIB_FIX_K3' if res['fixed_k3'] else 'none',
        'focal_px': round(float(res['camera_matrix'][0, 0]), 6),
        'camera_matrix': [
            [round(float(v), 6) for v in row] for row in res['camera_matrix']
        ],
        'distortion_coeffs': [round(float(v), 6) for v in d],
    }


# ————————————————————————————————————— 主流程 —————————————————————————————————————
def main():
    global PATTERN_SIZE, SQUARE_SIZE_MM, CAPTURE_DIR

    ap = argparse.ArgumentParser(
        description='相机内参标定(棋盘格)',
        epilog='不给文件夹就从相机实时采; 给了就只算那个文件夹里的 png')
    ap.add_argument('folder', nargs='?', help='图片文件夹(可选)')
    ap.add_argument('--board', nargs=2, type=int, metavar=('COLS', 'ROWS'),
                    help='内角点 列数 行数 (默认 %d %d). '
                         '数的是黑白交点数, 不是格子数'
                         % (PATTERN_SIZE[0], PATTERN_SIZE[1]))
    ap.add_argument('--square-size', type=float,
                    help='方格边长 mm (默认 %g)' % SQUARE_SIZE_MM)
    ap.add_argument('--save-dir', type=pathlib.Path,
                    help='采集图保存目录 (默认 %s)' % CAPTURE_DIR)
    ap.add_argument('--exposure', type=float, default=None,
                    help='曝光 µs, 不给就用 HikCamera 默认 15000')
    ap.add_argument('--gain', type=float, default=None,
                    help='增益 dB, 不给就用 HikCamera 默认 16')
    args = ap.parse_args()

    # 允许换板子: 覆盖模块级常量, 下面的函数都会读到新值
    if args.board:
        PATTERN_SIZE = (int(args.board[0]), int(args.board[1]))
    if args.square_size:
        SQUARE_SIZE_MM = float(args.square_size)
    if args.save_dir:
        CAPTURE_DIR = args.save_dir

    print('板子: 内角点 %dx%d, 方格 %.2f mm'
          % (PATTERN_SIZE[0], PATTERN_SIZE[1], SQUARE_SIZE_MM))
    if PATTERN_SIZE == (11, 8) and abs(SQUARE_SIZE_MM - 10.0) < 1e-9:
        pass
    else:
        print('      (当前板的规格: 如果你手上不是 11x8 / 10mm, '
              '请用 --board 和 --square-size 指定)')

    if args.folder:
        images = collect_from_folder(args.folder)
    else:
        images = collect_from_camera(args.exposure, args.gain)

    if not images:
        raise SystemExit('没有采到任何图像')

    result = calibrate(images)
    if result is None or not result.get('ok'):
        reason = (result or {}).get('reason', '未知原因')
        raise SystemExit('标定失败: %s' % reason)

    _report(result)

    out = HERE / 'distortionCoeffs_cameraMatrix_config.json'
    _dump(_payload(result), out)
    print('已写入: %s' % out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
