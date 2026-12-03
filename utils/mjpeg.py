# 浏览器的 HTTP MJPEG 实时预览
# 定时读取视觉服务提供的最新图像，叠加预览帧率、批次 ID、帧号和观察码。
# 独立编码线程把有变化的画面编码为 JPEG，HTTP 客户端共用最新编码结果。
# 通过 / 或 /stream.mjpg 获取 multipart 图像流。每帧附带 X-Task-Run-Id 和 X-Frame-Seq。
# 预览端口和更新频率由 display.mjpeg_port、display.mjpeg_fps 配置。

"""Encode the newest preview once, independently of acquisition, detection and HTTP clients."""

from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import logging
from threading import Condition, Event, Thread
import time

import cv2


def annotate_preview(source, key, fps):
    run, seq, code, snapshot = key
    frame = source.copy()
    rate = f"MJPEG {fps:.1f} FPS" if fps is not None else "MJPEG --.- FPS"
    if snapshot:
        rate = "MJPEG 0.0 FPS | SNAPSHOT"
    font = cv2.FONT_HERSHEY_SIMPLEX
    (width, height), baseline = cv2.getTextSize(rate, font, 0.65, 2)
    cv2.rectangle(frame, (6, 5), (18 + width, 13 + height + baseline), (20, 20, 20), cv2.FILLED)
    cv2.putText(frame, rate, (12, 10 + height), font, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    label = f"{run or 'idle'}  frame {seq}" + (f"  obs {code}" if code is not None else "")
    cv2.putText(frame, label, (12, frame.shape[0] - 14), font, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
    return frame


class MjpegPreview:
    def __init__(self, host, port, fps, snapshot):
        self.changed = Condition()
        self.done = Event()
        self.packet = None
        self.packet_is_snapshot = False
        self.snapshot = snapshot
        self.period = 1 / fps
        preview = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path not in ("/", "/stream.mjpg"):
                    self.send_error(404)
                    return
                self.connection.settimeout(3)
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                previous = None
                try:
                    while not preview.done.is_set():
                        with preview.changed:
                            preview.changed.wait_for(lambda: preview.done.is_set() or
                                (preview.packet is not None and preview.packet is not previous), timeout=1)
                            if preview.done.is_set():
                                return
                            # Resend the cached snapshot so the browser keeps receiving complete MJPEG parts.
                            if preview.packet is None or (preview.packet is previous and not preview.packet_is_snapshot):
                                continue
                            previous = preview.packet
                        self.wfile.write(previous)
                except OSError:
                    return

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer((host, port), Handler)
        self.http = Thread(target=self.server.serve_forever, name="vision-http", daemon=True)
        self.encoder = Thread(target=self._encode, name="vision-jpeg", daemon=True)
        self.http.start()
        self.encoder.start()

    def _encode(self):
        last_key = None
        encoded_at = deque()
        measured_at, count = time.monotonic(), 0
        while not self.done.is_set():
            started = time.monotonic()
            view = self.snapshot()
            if view is None:
                with self.changed:
                    self.packet = None
                last_key = None
                encoded_at.clear()
            elif view[0] != last_key:
                key, source = view
                run, seq, _, snapshot = key
                while encoded_at and started - encoded_at[0] > 2:
                    encoded_at.popleft()
                fps = len(encoded_at) / (started - encoded_at[0]) if encoded_at else None
                frame = annotate_preview(source, key, fps)
                ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    jpeg = encoded.tobytes()
                    header = (f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n"
                              f"X-Task-Run-Id: {run or ''}\r\nX-Frame-Seq: {seq}\r\n\r\n").encode("ascii")
                    with self.changed:
                        self.packet = header + jpeg + b"\r\n"
                        self.packet_is_snapshot = snapshot
                        self.changed.notify_all()
                    last_key = key
                    count += 1
                    if snapshot:
                        encoded_at.clear()
                    else:
                        encoded_at.append(started)
            elapsed = started - measured_at
            if elapsed >= 30:
                logging.getLogger("vision").info("preview_fps=%.2f", count / elapsed)
                measured_at, count = started, 0
            self.done.wait(max(0, self.period - (time.monotonic() - started)))

    def close(self):
        self.done.set()
        with self.changed:
            self.changed.notify_all()
        self.server.shutdown()
        self.server.server_close()
        self.http.join()
        self.encoder.join(timeout=1)
