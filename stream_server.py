# -*- coding: utf-8 -*-
"""HTTP MJPEG 推流（方案 A：在持有相机的进程里推'画完框'的帧）

为什么在这边：MVS 相机是独占的，谁 OpenDevice 谁才能取图，
所以推流线程必须和 main.py 同一个进程。

用法（main.py 里已经接好）：
    python3 main.py --stream 8080
然后任意浏览器打开：
    http://<jetson-ip>:8080/          (网页 + 画面)
    http://<jetson-ip>:8080/stream    (纯 MJPEG 流)
OpenCV 也能直接读：
    cv2.VideoCapture("http://192.168.55.1:8080/stream")
"""
from __future__ import annotations

import threading
import time

import cv2
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PAGE = (
    "<!doctype html><html><head><meta charset='utf-8'>"
    "<title>ArmorVision</title>"
    "<style>body{margin:0;background:#111;color:#eee;font-family:sans-serif}"
    "h1{font-size:14px;margin:6px 10px;font-weight:400}"
    "img{display:block;max-width:100%;height:auto}</style></head>"
    "<body><h1>ArmorVision 实时画面 &nbsp;|&nbsp; /stream</h1>"
    "<img src='/stream'></body></html>"
).encode("utf-8")


class _Hub:
    """最新一帧的 JPEG。推流线程只写，每个 HTTP 连接各读各的。"""

    def __init__(self, quality=70, max_width=960):
        self.quality = int(quality)
        self.max_width = int(max_width)
        self._cv = threading.Condition()
        self._jpeg = None
        self._seq = 0

    def publish(self, frame):
        if frame is None:
            return
        h, w = frame.shape[:2]
        if self.max_width and w > self.max_width:
            s = self.max_width / float(w)
            frame = cv2.resize(
                frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA
            )
        ok, buf = cv2.imencode(
            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), self.quality]
        )
        if not ok:
            return
        data = buf.tobytes()
        with self._cv:
            self._jpeg = data
            self._seq += 1
            self._cv.notify_all()

    def wait(self, last_seq, timeout=1.0):
        with self._cv:
            if self._seq == last_seq:
                self._cv.wait(timeout)
            return self._jpeg, self._seq


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):   # 静音，别刷屏
        pass

    def do_GET(self):
        hub = getattr(self.server, "hub", None)
        if hub is None:
            self.send_error(503, "no stream")
            return
        if self.path in ("/", "/index.html"):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(PAGE)))
            self.end_headers()
            self.wfile.write(PAGE)
            return
        if not self.path.startswith("/stream"):
            self.send_error(404, "not found")
            return

        self.send_response(200)
        self.send_header("Age", "0")
        self.send_header("Cache-Control", "no-cache, private")
        self.send_header("Pragma", "no-cache")
        self.send_header("Content-Type",
                         "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        last = -1
        try:
            while True:
                jpeg, seq = hub.wait(last, timeout=1.0)
                if seq == last or jpeg is None:
                    continue
                last = seq
                self.wfile.write(b"--frame\r\n")
                self.wfile.write(b"Content-Type: image/jpeg\r\n")
                self.wfile.write(
                    ("Content-Length: %d\r\n\r\n" % len(jpeg)).encode("ascii")
                )
                self.wfile.write(jpeg)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return
        except Exception:
            return


class StreamServer:
    def __init__(self, port=8080, host="0.0.0.0", quality=70, max_width=960):
        self.hub = _Hub(quality=quality, max_width=max_width)
        self.host = host
        self.port = int(port)
        self._httpd = None
        self._thread = None

    def start(self):
        self._httpd = ThreadingHTTPServer((self.host, self.port), _Handler)
        self._httpd.daemon_threads = True
        self._httpd.hub = self.hub
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            name="http-stream",
            daemon=True,
        )
        self._thread.start()
        print("[stream] http://%s:%d/  (/stream)" % (self.host, self.port),
              flush=True)
        return self

    def publish(self, frame):
        self.hub.publish(frame)

    def close(self):
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None


if __name__ == "__main__":
    # 冒烟测试: 不接相机, 自己造一张动图推流
    srv = StreamServer(port=8080).start()
    import numpy as np
    n = 0
    try:
        while True:
            img = np.zeros((540, 960, 3), dtype="uint8")
            n += 1
            cv2.putText(img, "test %d" % n, (40, 200),
                        cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 0), 4)
            srv.publish(img)
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
