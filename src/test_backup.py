# -*- coding: utf-8 -*-
import math
import queue
import threading

import cv2
import numpy as np

from HikCamera import HikCamera
from armorDetect import armorDetector


"""
单相机识别调试脚本: 海康相机 -> YOLO -> 数字外接矩形 -> 画面

>> 传入: 无
   输出: YOLO 检测框, YOLO 关键点, 细化后的四边形, 每个候选的代价

1.目标装甲板没有灯条, 唯一的标识是板上的数字, 所以细化要找回的是"数字的最小外接矩形"
   矩形由 cv2.minAreaRect 给出, 不再用 approxPolyDP 去逼近:
   数字的轮廓不是四边形, 硬逼四个点只会得到一个歪掉的多边形, 而不是贴着数字的框

2.只用 YOLO 的检测框定位 ROI, 框以外的画面完全不看
3.ROI 里做四种二值化, 每种取最大的三个轮廓, 全部算成外接矩形后挑一个:
   代价 = 中心偏移 + 权重 * |ln(面积比)|, 也就是"哪个最像检测框圈的东西"
   和以前按边缘梯度打分相反 —— 数字的框边落在空白处, 梯度恰恰是零, 按梯度打分只会选到歪框
4.面积比、中心偏移、边长比不合理的候选直接淘汰; 一个都不剩就原样返回 YOLO 的角点

按键:
   1/2/3/4  强制只用一个二值化方法      0  回到自动选最优
   r        打开/关闭细化, 用来和 YOLO 原始关键点对比
   d        显示 ROI 和四种二值化的中间结果
   q / ESC  退出
"""


#———————————————————————————————— ROI ————————————————————————————————
# ROI 按检测框尺寸自适应外扩: 距离远时框小, 固定像素会把整幅画面都包进来
ROI_MARGIN_RATIO = 0.35
ROI_MARGIN_MIN_PX = 10
ROI_MARGIN_MAX_PX = 80

# ROI 太小说明检测框本身就有问题, 不做细化
MIN_ROI_SIDE_PX = 24

#————————————————————————————— 候选四边形 —————————————————————————————
# 每种二值化最多取几个轮廓参与评选
CONTOURS_PER_METHOD = 3

# 轮廓面积下限(像素²), 再小就是噪点
MIN_CONTOUR_AREA_PX = 60.0

# 候选面积相对检测框面积的范围: 差太多说明抓到的不是框里的那个数字
AREA_RATIO_MIN = 0.25
AREA_RATIO_MAX = 2.50

# 候选中心相对检测框中心的偏移上限(占检测框对角线比例)
SHIFT_RATIO_MAX = 0.35

# 最短边 / 最长边 的下限, 数字"1"侧过来时已经很扁了
EDGE_RATIO_MIN = 0.10

#———————————————————————————————— 代价 ————————————————————————————————
# 代价 = 中心偏移 + 权重 * |ln(面积比)|, 越小越贴近检测框圈住的东西
COST_AREA_WEIGHT = 0.50

# 代价上限, 超过就认为整张 ROI 里没有像样的数字, 原样用 YOLO 的角点
MAX_COST = 0.70

#———————————————————————————————— 显示 ————————————————————————————————
WINDOW_NAME = "detect"
DISPLAY_WIDTH = 960
DISPLAY_HEIGHT = 720

HUD_FONT_SCALE = 0.55

# 调试面板里每种二值化的缩略图尺寸
PANEL_TILE_WIDTH = 150
PANEL_TILE_HEIGHT = 110

METHOD_NAMES = ("adaptive", "otsu_inv", "otsu", "canny")
#—————————————————————————————————————————————————————————————————————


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
        # 用严格小于, 分数打平时优先靠前的方法, 免得绿框在几帧之间来回跳颜色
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


def camera_worker(frame_queue, stop_event, error_queue):
    """独占 HikCamera, 只负责取流, 保证 SDK 内部队列不被堆积"""
    try:
        with HikCamera() as camera:
            while not stop_event.is_set():
                frame, timestamp = camera.read()
                if frame is None:
                    continue
                put_latest(frame_queue, (timestamp, frame))
    except Exception as exc:
        error_queue.put(f"[camera] {exc}")
        stop_event.set()


def main():
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, DISPLAY_WIDTH, DISPLAY_HEIGHT)

    frame_queue = queue.Queue(maxsize=1)
    error_queue = queue.Queue()
    stop_event = threading.Event()

    # YOLO 实例只在本线程使用
    detector = armorDetector()
    detector.warmup()
    print("[init] YOLO 就绪, 等待相机画面", flush=True)

    camera_thread = threading.Thread(
        target=camera_worker,
        args=(frame_queue, stop_event, error_queue),
        name="camera",
        daemon=True,
    )
    camera_thread.start()

    show_panel = True
    refine_enabled = True
    forced_method = None

    frame_count = 0
    fps_value = 0.0
    fps_time = cv2.getTickCount()

    try:
        while True:
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord("q"):
                break
            if key == ord("d"):
                show_panel = not show_panel
            if key == ord("r"):
                refine_enabled = not refine_enabled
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
                _, frame = frame_queue.get(timeout=0.02)
            except queue.Empty:
                continue

            lines = []

            for order, (box, corners) in enumerate(detector.detect_with_boxes(frame)):
                # 调试面板只画第一块, 多了画面放不下
                refined, info, panel = refine_corners(
                    frame, box, corners,
                    forced_method if refine_enabled else "off",
                    show_panel and order == 0,
                )
                draw_detection(frame, box, corners, refined, info)

                lines.append(
                    "#%d %-8s %s cost %.2f area %.2f shift %.2f"
                    % (
                        order,
                        info["method"],
                        "OK" if info["accept"] else "--",
                        info["cost"],
                        info.get("area_ratio", 0.0),
                        info.get("shift_ratio", 0.0),
                    )
                )

                if order == 0:
                    draw_panel(frame, panel)

            lines.insert(0, "FPS %5.1f  refine %s  %s" % (
                fps_value,
                "on " if refine_enabled else "off",
                "auto" if forced_method is None else forced_method,
            ))

            frame_count += 1
            elapsed = (cv2.getTickCount() - fps_time) / cv2.getTickFrequency()
            if elapsed >= 0.5:
                fps_value = frame_count / elapsed
                frame_count = 0
                fps_time = cv2.getTickCount()

            draw_hud(frame, lines)
            cv2.imshow(WINDOW_NAME, frame)

    except KeyboardInterrupt:
        pass
    except Exception as exc:
        print(f"[ERROR] {exc}")
    finally:
        stop_event.set()

        if camera_thread.is_alive():
            camera_thread.join(timeout=1.0)

        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
