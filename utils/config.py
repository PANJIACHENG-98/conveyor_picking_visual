"""Read the runtime configuration shared by the vision server and client."""

import json
import math
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "config.json"
CAMERA_TYPES = ("realsense", "orbbec")


def load_config():
    try:
        with CONFIG_PATH.open(encoding="utf-8") as stream:
            config = json.load(stream)
        _validate_config(config)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValueError(f"配置读取失败 {CONFIG_PATH}：{error}") from error
    return config


def _validate_config(config):
    camera = config["camera"]
    active = camera["active"]
    if active not in CAMERA_TYPES:
        raise ValueError("camera.active 须为 realsense 或 orbbec")

    profile = camera["profiles"][active]
    serial = profile["serial"]
    if serial is not None and (not isinstance(serial, str) or not serial.strip()):
        raise ValueError(f"camera.profiles.{active}.serial 须为序列号字符串或 null")
    if profile["T_head_camera"] is not None and serial is None:
        raise ValueError(f"使用 {active} 手眼外参时须填写标定相机的 serial")

    for stream in ("color", "depth"):
        size = profile[stream]
        if not isinstance(size, list) or len(size) != 3 or any(
            type(value) is not int or value <= 0 for value in size
        ):
            raise ValueError(f"{active}.{stream} 须为 [宽, 高, 帧率] 三个正整数")
    width, height, _ = profile["color"]
    for name in ("item_roi", "tag_roi"):
        roi = profile[name]
        if not isinstance(roi, list) or len(roi) != 4 or any(type(value) is not int for value in roi):
            raise ValueError(f"{active}.{name} 须为 [x1, y1, x2, y2] 四个整数")
        x1, y1, x2, y2 = roi
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"{active}.{name} 超出彩色画面 {width}×{height} 或面积为零")

    intrinsics = profile["intrinsics"]
    if intrinsics is not None and intrinsics["image_size"] != [width, height]:
        raise ValueError(f"{active}.intrinsics.image_size 须与 color 的分辨率一致")

    network = config["network"]
    for field in ("bind_host", "server_host"):
        if not isinstance(network[field], str) or not network[field].strip():
            raise ValueError(f"network.{field} 须为非空字符串")
    if type(network["port"]) is not int or not 1 <= network["port"] <= 65535:
        raise ValueError("network.port 须为 1 至 65535 的整数")
    if type(network["timeout_ms"]) is not int or network["timeout_ms"] <= 0:
        raise ValueError("network.timeout_ms 须为正整数")
    processing_timeout = network.setdefault("processing_timeout_ms", min(5000, network["timeout_ms"]))
    capture_timeout = network.setdefault("capture_timeout_ms", min(1000, processing_timeout))
    if type(processing_timeout) is not int or type(capture_timeout) is not int or not (
        0 < capture_timeout <= processing_timeout <= network["timeout_ms"]
    ):
        raise ValueError("须满足 0 < network.capture_timeout_ms ≤ processing_timeout_ms ≤ timeout_ms")

    model = config["model"]
    for field in ("engine", "weights"):
        path = model[field]
        if not (isinstance(path, str) and path.strip()) and not (field == "engine" and path is None):
            raise ValueError(f"model.{field} 须为非空路径，engine 可为 null")

    detection = config["detection"]
    for field in ("conf_threshold", "iou_threshold"):
        value = detection[field]
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError(f"detection.{field} 须为 0 至 1 的数值")
    class_ids = detection["target_class_ids"]
    if class_ids is not None and (
        not isinstance(class_ids, list) or any(type(value) is not int or value < 0 for value in class_ids)
    ):
        raise ValueError("detection.target_class_ids 须为非负整数列表或 null")

    piston = config.setdefault("piston", {})
    if "nominal_radius_mm" not in piston and piston.get("diameter_mm") is not None:
        diameter = piston["diameter_mm"]
        if not (type(diameter) in (int, float) and math.isfinite(diameter) and diameter > 0):
            raise ValueError("旧配置的 piston.diameter_mm 须为有限正数")
        piston["nominal_radius_mm"] = diameter / 2
    radius_mm = piston.get("nominal_radius_mm")
    if radius_mm is not None and not (
        type(radius_mm) in (int, float) and math.isfinite(radius_mm) and radius_mm > 0
    ):
        raise ValueError("piston.nominal_radius_mm 须为有限正数或 null")
    tolerance = piston.get("radius_tolerance_percent")
    if tolerance is not None and (
        type(tolerance) not in (int, float) or not 0 < tolerance < 100 or radius_mm is None
    ):
        raise ValueError("piston.radius_tolerance_percent 须大于 0、小于 100，且须同时配置先验半径")
    _validate_ratio(piston.setdefault("min_depth_coverage", 0.35), "piston.min_depth_coverage")
    _validate_ratio(piston.setdefault("min_plane_inlier_ratio", 0.5), "piston.min_plane_inlier_ratio")
    stationarity = piston.setdefault("stationarity", None)
    if stationarity is not None:
        for field in ("sample_count", "min_span_ms"):
            if type(stationarity[field]) is not int or stationarity[field] <= 0:
                raise ValueError(f"piston.stationarity.{field} 须为正整数")
        if stationarity["sample_count"] < 2 or stationarity["min_span_ms"] >= processing_timeout:
            raise ValueError("静止判定至少取两帧，min_span_ms 须小于处理预算")
        for field in ("max_shift_px", "max_shift_m"):
            value = stationarity[field]
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"piston.stationarity.{field} 须为有限正数")
        _validate_ratio(stationarity["min_iou"], "piston.stationarity.min_iou", positive=True)

    tag = config["tag"]
    _validate_ratio(tag.setdefault("min_slot_depth_coverage", 0.25), "tag.min_slot_depth_coverage")
    check_order = tag["check_order"]
    if not isinstance(check_order, list) or any(
        type(index) is not int or not 0 <= index < 18 for index in check_order
    ) or len(set(check_order)) != len(check_order) or not check_order:
        raise ValueError("tag.check_order 须为由 0 至 17 组成的非空列表，格号不能重复")

    display = config["display"]
    if display["remote_mode"] is not None and type(display["remote_mode"]) is not bool:
        raise ValueError("display.remote_mode 须为 true、false 或 null")
    if type(display["scale"]) not in (int, float) or not math.isfinite(display["scale"]) or display["scale"] <= 0:
        raise ValueError("display.scale 须为有限正数")
    if type(display["show_point_cloud"]) is not bool:
        raise ValueError("display.show_point_cloud 须为 true 或 false")


def _validate_ratio(value, field, *, positive=False):
    if type(value) not in (int, float) or not 0 <= value <= 1 or (positive and value == 0):
        raise ValueError(f"{field} 须为 0 至 1 的数值" + ("，且大于 0" if positive else ""))
