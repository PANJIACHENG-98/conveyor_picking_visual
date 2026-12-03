# 活塞候选的跨帧关联与静止判断
# PistonTracker.update 接收当前帧候选、相机源时间和 Jetson 的单调采集时间，候选带类别、检测框和三维中心。
# 同类别的候选按检测框 IoU 做一对一关联，匹配到原轨迹时沿用批次内的 target_id。
# 同一轨迹需满足最小帧数和最短时间跨度，同时检查像素中心和三维中心的最大偏移。
# 帧间隔超限会清空轨迹。确认移动后重建该目标的稳定窗口，关联冲突的候选要重新积累证据。
# 输出通过静止检查的候选、观察码和诊断明细。时间阈值用毫秒，中心偏移分别用像素和米。

"""Associate physically measured pistons and verify motion on distinct source frames."""

from collections import deque

import numpy as np


def box_iou(a, b):
    overlap = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    union = (a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - overlap
    return overlap / union if union > 0 else 0.0


class PistonTracker:
    def __init__(self, settings):
        self.settings = settings
        self.tracks = {}
        self.next_id = 1
        self.last_time = None
        self.last_capture = None

    def update(self, candidates, source_time, captured_at):
        settings = self.settings
        gap_ms = None if self.last_time is None else (source_time - self.last_time) * 1000
        host_gap = None if self.last_capture is None else (captured_at - self.last_capture) * 1000
        if gap_ms is not None and not (0 < gap_ms <= settings["max_gap_ms"] and 0 < host_gap <= settings["max_gap_ms"]):
            self.tracks.clear()
        self.last_time, self.last_capture = source_time, captured_at
        boxes = [np.asarray(c["candidate"]["bbox_xyxy"]) for c in candidates]
        matches = [
            [name for name, (prev_class, prev_box, _) in self.tracks.items()
             if prev_class == c["candidate"]["class_id"] and box_iou(box, prev_box) >= settings["min_iou"]]
            for c, box in zip(candidates, boxes)
        ]
        # Both directions must be unique. A merge or split breaks the identity.
        claims = [name for names in matches for name in names]
        following, accepted, evidence = {}, [], []
        codes = set()
        for c, box, names in zip(candidates, boxes, matches):
            if len(names) > 1 or (names and claims.count(names[0]) > 1):
                codes.add(5)
                evidence.append({"code": 5, "matches": names})
                continue
            if names:
                name = names[0]
                samples = self.tracks[name][2]
            else:
                name = f"piston-{self.next_id}"
                self.next_id += 1
                samples = deque()
            xy = (box[:2] + box[2:]) / 2
            xyz = np.asarray(c["xyz"])
            # Keep enough of the recent history to cover both required minima.
            while (len(samples) >= settings["sample_count"] and
                   min(source_time - samples[1][0], captured_at - samples[1][1]) * 1000 >= settings["min_span_ms"]):
                samples.popleft()
            shift_px = max((float(np.linalg.norm(xy - p)) for _, _, p, _ in samples), default=0.)
            shift_m = max((float(np.linalg.norm(xyz - p)) for _, _, _, p in samples), default=0.)
            moving = shift_px > settings["max_shift_px"] or shift_m > settings["max_shift_m"]
            if moving:
                samples.clear()
            samples.append((source_time, captured_at, xy, xyz))
            span_ms = min(source_time - samples[0][0], captured_at - samples[0][1]) * 1000
            code = 11
            if moving:
                code = 2
            elif len(samples) >= settings["sample_count"] and span_ms + 1e-6 >= settings["min_span_ms"]:
                code = 0
                accepted.append((name, c))
            following[name] = (c["candidate"]["class_id"], box, samples)
            codes.add(code)
            evidence.append({"target_id": name, "code": code, "samples": len(samples), "span_ms": span_ms,
                             "gap_ms": gap_ms, "shift_px": shift_px, "shift_m": shift_m})
        self.tracks = following
        code = next((c for c in (0, 5, 2, 11) if c in codes), 1)
        return accepted, code, evidence
