# 统一的 RGB-D 相机接口
# 通过 camera.active 选择 RealSense 或奥比中光 SDK，并按对应配置打开指定序列号和分辨率的流。
# 输出 BGR 彩色图、对齐到彩色像素网格的 uint16 深度图、彩色内参和 depth_scale_m。
# 深度原值乘以 depth_scale_m 得到米。深度和彩色图通过相同像素坐标取值。
# read_capture 清理排队帧，按各流的源帧时间戳去重，再换算到 Jetson 单调时钟估算源图年龄。
# 仅采集标定图或训练图时可关闭深度流，通过 read 读取彩色帧。

"""Capture BGR and raw depth aligned to the same color pixel grid."""

import logging
import time
from typing import NamedTuple, Optional

import cv2
import numpy as np


WINDOW_RGBD = "RGB | Aligned Depth"
LOG = logging.getLogger("vision")


class RGBDFrame(NamedTuple):
    color: np.ndarray
    depth: Optional[np.ndarray]
    camera_matrix: Optional[np.ndarray]
    distortion: Optional[np.ndarray]
    depth_scale_m: Optional[float]


class Capture(NamedTuple):
    frame: RGBDFrame
    received_at: float
    captured_at: float
    source_ids: tuple
    source_times: tuple

    @property
    def source_time(self):
        return self.source_times[0]


class RGBDCamera:
    def __init__(self, config, *, enable_depth=True):
        self.name = config["active"]
        profile = config["profiles"][self.name]
        self.image_size = tuple(profile["color"][:2])
        self.frame_period = 1 / (min(profile["color"][2], profile["depth"][2]) if enable_depth else profile["color"][2])
        self.last_source_ids = None
        self.last_source_times = None
        self.source_clock_offsets = None
        self.counter_rollback_reported = False
        self.intrinsics = calibrated_intrinsics(profile["intrinsics"], self.name)
        self.enable_depth = enable_depth
        backends = {"realsense": _RealSense, "orbbec": _Orbbec}
        self.backend = backends[self.name](profile, enable_depth)

    def __enter__(self):
        self.backend.start()
        self.last_source_ids = self.last_source_times = self.source_clock_offsets = None
        self.counter_rollback_reported = False
        return self

    def __exit__(self, *exc_info):
        self.backend.stop()

    def factory_rgb_intrinsics(self):
        return self.backend.factory_rgb_intrinsics()

    def read(self, timeout_ms=1000):
        capture = self.read_capture(timeout_ms)
        return None if capture is None else capture.frame

    def read_capture(self, timeout_ms, *, fresh=False):
        started = time.monotonic()
        deadline = started + timeout_ms / 1000
        if fresh:
            if not self.backend.discard_pending(deadline):
                return None
        while True:
            if fresh:
                timeout_ms = int((deadline - time.monotonic()) * 1000)
                if timeout_ms <= 0:
                    return None
            images = self.backend.read(timeout_ms)
            if images is not None:
                color, depth, depth_scale_m, received_at, source_ids, source_times = images
                if np.isfinite(source_times).all() and (
                    self.last_source_times is None
                    or all(new > old for new, old in zip(source_times, self.last_source_times))
                ):
                    break
            if not fresh:
                return None
        if (self.last_source_ids is not None and not self.counter_rollback_reported
            and any(new < old for new, old in zip(source_ids, self.last_source_ids))):
            LOG.warning("%s 帧计数回退 %s → %s，源帧时间戳均更新，继续取图",
                        self.name, self.last_source_ids, source_ids)
            self.counter_rollback_reported = True
        self.last_source_ids, self.last_source_times = source_ids, source_times

        # Map each clock independently and age the pair from its older frame.
        offsets = tuple(received_at - stamp for stamp in source_times)
        if self.source_clock_offsets is not None:
            offsets = tuple(min(old, new) for old, new in zip(self.source_clock_offsets, offsets))
        self.source_clock_offsets = offsets
        captured_at = min(started, *(stamp + offset for stamp, offset in zip(source_times, offsets))) - self.frame_period
        width, height = self.image_size
        if color.shape != (height, width, 3) or color.dtype != np.uint8:
            raise RuntimeError(f"{self.name} 彩色帧与配置不符：{color.shape} {color.dtype}")
        if not self.enable_depth:
            return Capture(RGBDFrame(color, None, None, None, None), received_at, captured_at, source_ids, source_times)
        if depth.shape != (height, width) or depth.dtype != np.uint16:
            raise RuntimeError(f"{self.name} 深度对齐尺寸或格式异常：{depth.shape} {depth.dtype}")
        if not np.isfinite(depth_scale_m) or depth_scale_m <= 0:
            raise RuntimeError(f"{self.name} 深度比例无效：{depth_scale_m}")
        if self.intrinsics is None:
            self.intrinsics = self.factory_rgb_intrinsics()
        return Capture(RGBDFrame(color, depth, *self.intrinsics, depth_scale_m), received_at, captured_at, source_ids, source_times)


def calibrated_intrinsics(data, name):
    if data is None:
        return None
    matrix = np.asarray(data["camera_matrix"], dtype=np.float64)
    distortion = np.asarray(data["distortion"], dtype=np.float64)
    if (
        matrix.shape != (3, 3)
        or not np.isfinite(matrix).all()
        or matrix[0, 0] <= 0
        or matrix[1, 1] <= 0
        or not np.allclose(matrix[2], [0, 0, 1])
    ):
        raise ValueError(f"{name}.intrinsics.camera_matrix 须为有效的 3×3 内参矩阵")
    if distortion.shape not in ((4,), (5,), (8,)) or not np.isfinite(distortion).all():
        raise ValueError(f"{name}.intrinsics.distortion 须为 4、5 或 8 项 OpenCV 畸变系数")
    return matrix, distortion.reshape(1, -1)


def _camera_matrix(fx, fy, cx, cy):
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)


class _RealSense:
    def __init__(self, profile, enable_depth):
        import pyrealsense2 as rs

        self.rs = rs
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        if profile["serial"] is not None:
            self.config.enable_device(profile["serial"])
        width, height, fps = profile["color"]
        self.config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        self.align = None
        if enable_depth:
            width, height, fps = profile["depth"]
            self.config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
            self.align = rs.align(rs.stream.color)

    def start(self):
        self.profile = self.pipeline.start(self.config)
        try:
            for _ in range(10):
                ready, _ = self.pipeline.try_wait_for_frames(300)
                if not ready:
                    break
        except BaseException:
            self.stop()
            raise

    def stop(self):
        self.pipeline.stop()

    def discard_pending(self, deadline):
        self.pipeline.poll_for_frames()  # Fetches the latest queued set and drops older sets.
        return time.monotonic() < deadline

    def frame_arrival_time(self, frame):
        # get_timestamp() can change clock domains with SDK metadata availability.
        arrival = self.rs.frame_metadata_value.time_of_arrival
        if frame.supports_frame_metadata(arrival):
            stamp_ms = frame.get_frame_metadata(arrival)
            if stamp_ms > 0:
                return stamp_ms / 1000
        if frame.get_frame_timestamp_domain() == self.rs.timestamp_domain.system_time:
            stamp_ms = frame.get_timestamp()
            if stamp_ms > 0:
                return stamp_ms / 1000
        return float("nan")

    def read(self, timeout_ms):
        ready, frames = self.pipeline.try_wait_for_frames(timeout_ms)
        if not ready:
            return None
        received_at = time.monotonic()
        color = frames.get_color_frame()
        if not color:
            return None
        source_ids = (color.get_frame_number(),)
        source_times = (self.frame_arrival_time(color),)
        if self.align is not None:
            depth = frames.get_depth_frame()
            if not depth:
                return None
            source_ids += (depth.get_frame_number(),)
            source_times += (self.frame_arrival_time(depth),)
            frames = self.align.process(frames)
        color = frames.get_color_frame()
        if not color:
            return None
        if self.align is None:
            return np.array(color.get_data()), None, None, received_at, source_ids, source_times
        depth = frames.get_depth_frame()
        if not depth:
            return None
        return np.array(color.get_data()), np.array(depth.get_data()), float(depth.get_units()), received_at, source_ids, source_times

    def factory_rgb_intrinsics(self):
        color_profile = self.profile.get_stream(self.rs.stream.color).as_video_stream_profile()
        intrinsics = color_profile.get_intrinsics()
        model = intrinsics.model
        distortion_type = self.rs.distortion
        if model == distortion_type.none:
            distortion = np.zeros(5)
        else:
            distortion = np.asarray(intrinsics.coeffs, dtype=np.float64)
            if np.any(distortion) and model != distortion_type.brown_conrady:
                raise RuntimeError(f"RealSense 畸变模型 {model} 需要填写 OpenCV 标定内参")
        return (
            _camera_matrix(intrinsics.fx, intrinsics.fy, intrinsics.ppx, intrinsics.ppy),
            distortion.reshape(1, -1),
        )


class _Orbbec:
    def __init__(self, profile, enable_depth):
        import pyorbbecsdk as ob

        self.ob = ob
        self.context = ob.Context()
        devices = self.context.query_devices()
        serial = profile["serial"]
        if serial is None:
            if devices.get_count() != 1:
                raise RuntimeError("请连接一台奥比中光相机，使用多台时须填写 serial")
            device = devices.get_device_by_index(0)
        else:
            device = devices.get_device_by_serial_number(serial)
            if not device:
                raise RuntimeError(f"未找到序列号为 {serial} 的奥比中光相机")

        self.pipeline = ob.Pipeline(device)
        self.config = ob.Config()
        self.color_profile = self._stream_profile(
            ob.OBSensorType.COLOR_SENSOR, profile["color"],
            ("MJPG", "RGB", "BGR", "YUYV", "YUY2", "UYVY", "NV12"),
        )
        self.config.enable_stream(self.color_profile)
        self.align = None
        if enable_depth:
            depth_profile = self._stream_profile(
                ob.OBSensorType.DEPTH_SENSOR, profile["depth"], ("Y16", "Z16")
            )
            self.config.enable_stream(depth_profile)
            self.config.set_frame_aggregate_output_mode(ob.OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)
            self.align = ob.AlignFilter(align_to_stream=ob.OBStreamType.COLOR_STREAM)
            self.align.set_match_target_resolution(True)

    def _stream_profile(self, sensor, stream, formats):
        profiles = self.pipeline.get_stream_profile_list(sensor)
        width, height, fps = stream
        for name in formats:
            fmt = getattr(self.ob.OBFormat, name, None)
            if fmt is None:
                continue
            try:
                profile = profiles.get_video_stream_profile(width, height, fmt, fps)
            except self.ob.OBError:
                continue
            if profile:
                return profile
        raise RuntimeError(f"奥比中光 {sensor} 不支持配置的 {width}×{height}@{fps}")

    def start(self):
        if self.align is not None:
            self.pipeline.enable_frame_sync()
        self.pipeline.start(self.config)

    def stop(self):
        self.pipeline.stop()

    def discard_pending(self, deadline):
        while time.monotonic() < deadline:
            if not self.pipeline.wait_for_frames(1):
                return True
        return False

    def read(self, timeout_ms):
        frames = self.pipeline.wait_for_frames(timeout_ms)
        if not frames:
            return None
        received_at = time.monotonic()
        color = frames.get_color_frame()
        if not color:
            return None
        source_ids = (color.get_index(),)
        source_times = (color.get_timestamp_us() / 1_000_000,)
        if self.align is not None:
            depth = frames.get_depth_frame()
            if not depth:
                return None
            source_ids += (depth.get_index(),)
            source_times += (depth.get_timestamp_us() / 1_000_000,)
            aligned = self.align.process(frames)
            if not aligned:
                return None
            frames = aligned.as_frame_set()
            if not frames:
                return None

        color = frames.get_color_frame()
        if not color:
            return None
        if self.align is None:
            return self._color_to_bgr(color), None, None, received_at, source_ids, source_times

        depth = frames.get_depth_frame()
        if not depth:
            return None
        depth_image = np.frombuffer(depth.get_data(), dtype=np.uint16).reshape(
            depth.get_height(), depth.get_width()
        )
        scale_m = float(depth.get_depth_scale()) / 1000.0
        return self._color_to_bgr(color), depth_image.copy(), scale_m, received_at, source_ids, source_times

    def _color_to_bgr(self, frame):
        width, height = frame.get_width(), frame.get_height()
        data = np.frombuffer(frame.get_data(), dtype=np.uint8)
        fmt = frame.get_format().name
        if fmt == "MJPG":
            image = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError("奥比中光彩色帧 MJPG 解码失败")
            return image
        if fmt == "BGR":
            return data.reshape(height, width, 3).copy()
        if fmt == "RGB":
            return cv2.cvtColor(data.reshape(height, width, 3), cv2.COLOR_RGB2BGR)
        if fmt == "NV12":
            return cv2.cvtColor(data.reshape(height * 3 // 2, width), cv2.COLOR_YUV2BGR_NV12)
        if fmt in ("YUYV", "YUY2", "UYVY"):
            code = cv2.COLOR_YUV2BGR_UYVY if fmt == "UYVY" else cv2.COLOR_YUV2BGR_YUY2
            return cv2.cvtColor(data.reshape(height, width, 2), code)
        raise RuntimeError(f"不支持奥比中光彩色帧格式：{fmt}")

    def factory_rgb_intrinsics(self):
        intrinsics = self.color_profile.get_intrinsic()
        distortion = self.color_profile.get_distortion()
        model = distortion.model.name
        if model == "NONE":
            coeffs = [0.0] * 5
        elif model in ("BROWN_CONRADY", "BROWN_CONRADY_K6"):
            coeffs = [distortion.k1, distortion.k2, distortion.p1, distortion.p2, distortion.k3]
            if model == "BROWN_CONRADY_K6":
                coeffs.extend([distortion.k4, distortion.k5, distortion.k6])
        else:
            raise RuntimeError(f"奥比中光畸变模型 {model} 需要填写 OpenCV 标定内参")
        return (
            _camera_matrix(intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy),
            np.asarray([coeffs], dtype=np.float64),
        )
