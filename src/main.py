# -*- coding: utf-8 -*-
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass

import cv2

from HikCamera import HikCamera


WINDOW_NAME = "HikCamera"
DISPLAY_WIDTH = 960
DISPLAY_HEIGHT = 720
QUEUE_TIMEOUT = 0.05

# 用最近若干帧统计帧率, 避免单帧抖动
FPS_WINDOW_SIZE = 30

# 终端打印帧率的间隔(秒)
FPS_PRINT_INTERVAL = 0.5


@dataclass(frozen=True)
class FramePacket:
    """相机线程 -> 检测线程"""
    sequence: int
    timestamp: float
    frame: object


@dataclass(frozen=True)
class DetectionPacket:
    """检测线程 -> 主线程(PnP/EKF)"""
    sequence: int
    timestamp: float
    frame: object
    corners: list


class FpsTracker:
    """按最近若干帧的时间戳统计帧率, 可跨线程调用"""

    def __init__(self, window_size: int = FPS_WINDOW_SIZE):
        self._lock = threading.Lock()
        self._timestamps = deque(maxlen=window_size)

    def tick(self, timestamp):
        """记录一帧的时间戳"""
        with self._lock:
            self._timestamps.append(timestamp)

    def value(self):
        """返回最近窗口内的平均帧率"""
        with self._lock:
            if len(self._timestamps) < 2:
                return 0.0

            elapsed = self._timestamps[-1] - self._timestamps[0]
            if elapsed <= 0.0:
                return 0.0

            return (len(self._timestamps) - 1) / elapsed


def put_latest(target_queue, item):
    """只保留最新数据, 不积压旧画面"""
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
    """独占 HikCamera, 只负责取流"""
    try:
        with HikCamera() as camera:
            sequence = 0
            while not stop_event.is_set():
                frame, timestamp = camera.read()
                if frame is None:
                    continue

                sequence += 1
                put_latest(
                    frame_queue,
                    FramePacket(sequence, timestamp, frame),
                )
    except Exception as exc:
        error_queue.put(f"[camera] {exc}")
        stop_event.set()


def detect_worker(frame_queue, detection_queue, stop_event, error_queue, detect_fps):
    """独占 YOLO 实例, 只负责检测"""
    try:
        from armorDetect import armorDetector

        detector = armorDetector()     # 实例只存在于本线程
        detector.warmup()

        while not stop_event.is_set():
            try:
                packet = frame_queue.get(timeout=QUEUE_TIMEOUT)
            except queue.Empty:
                continue

            corners = detector.detect(packet.frame)

            detect_fps.tick(time.monotonic())

            put_latest(
                detection_queue,
                DetectionPacket(
                    packet.sequence,
                    packet.timestamp,
                    packet.frame,
                    corners,
                ),
            )
    except Exception as exc:
        error_queue.put(f"[detect] {exc}")
        stop_event.set()


def draw_corners(frame, corners):
    """在显示副本上画四边形"""
    for points in corners:
        integer_points = points.astype("int32").reshape((-1, 1, 2))
        cv2.polylines(
            frame,
            [integer_points],
            isClosed=True,
            color=(0, 255, 0),
            thickness=2,
        )


def main():
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, DISPLAY_WIDTH, DISPLAY_HEIGHT)

    frame_queue = queue.Queue(maxsize=1)
    detection_queue = queue.Queue(maxsize=1)
    error_queue = queue.Queue()
    stop_event = threading.Event()

    detect_fps = FpsTracker()
    next_fps_print = time.monotonic() + FPS_PRINT_INTERVAL

    camera_thread = threading.Thread(
        target=camera_worker,
        args=(frame_queue, stop_event, error_queue),
        name="camera",
        daemon=True,
    )
    detect_thread = threading.Thread(
        target=detect_worker,
        args=(
            frame_queue,
            detection_queue,
            stop_event,
            error_queue,
            detect_fps,
        ),
        name="detect",
        daemon=True,
    )

    try:
        camera_thread.start()
        detect_thread.start()

        while not stop_event.is_set():
            try:
                message = error_queue.get_nowait()
            except queue.Empty:
                pass
            else:
                print(f"[ERROR] {message}")
                break

            now = time.monotonic()
            if now >= next_fps_print:
                print(f"[FPS] YOLO: {detect_fps.value():6.1f}", flush=True)
                next_fps_print = now + FPS_PRINT_INTERVAL

            try:
                packet = detection_queue.get(timeout=0.01)
            except queue.Empty:
                pass
            else:
                draw_corners(packet.frame, packet.corners)
                cv2.imshow(WINDOW_NAME, packet.frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord("q"):
                break

    except KeyboardInterrupt:
        pass
    except Exception as exc:
        print(f"[ERROR] 主程序运行失败: {exc}")
    finally:
        stop_event.set()

        for thread in (camera_thread, detect_thread):
            if thread.is_alive():
                thread.join(timeout=1.0)

        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()