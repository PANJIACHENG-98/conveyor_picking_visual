# 视觉运行配置读取与校验
# load_config 合并 system_config.json 和 tuning_config.json，供服务、客户端和调试工具共享。
# 校验当前相机的序列号、图像尺寸和 ROI，以及网络超时、模型配置、检测阈值、码位顺序和显示参数。
# 读取活塞的先验尺寸、点云拟合和 V1 稳定窗口设置。旧版拟合参数会归入 piston.fitting。
# 相机 ROI 使用像素坐标，活塞先验半径使用毫米。网络超时和 V1 时间窗口使用毫秒。

"""Read the runtime configuration shared by the vision server and client."""

import json
import math
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SYSTEM_CONFIG_PATH = PROJECT_ROOT / "config" / "system_config.json"
TUNING_CONFIG_PATH = SYSTEM_CONFIG_PATH.with_name("tuning_config.json")
LEGACY_CONFIG_PATH = SYSTEM_CONFIG_PATH.with_name("config.json")
CAMERA_TYPES = ("realsense", "orbbec")
TUNING_SECTIONS = {"detection", "piston", "vision_v1", "tag", "display"}
PISTON_FITTING_DEFAULTS = {
    "min_depth_m": 0.15,
    "max_depth_m": 2.0,
    "min_depth_coverage": 0.35,
    "legacy_box_shrink_ratio": 0.05,
    "plane_distance_threshold_mm": 4.0,
    "min_plane_points": 100,
    "ransac_sample_points": 3,
    "ransac_iterations": 1000,
    "min_plane_inlier_ratio": 0.5,
    "min_circle_hull_points": 6,
    "circle_direction_count": 32,
    "max_circle_residual_ratio": 0.07,
}


def piston_fitting_settings(piston, v1=None):
    """Resolve older configs and use explicit piston.fitting values first."""
    settings = dict(PISTON_FITTING_DEFAULTS)
    for key in ("min_depth_coverage", "min_plane_inlier_ratio"):
        if key in piston:
            settings[key] = piston[key]
    if v1 is not None and "max_circle_residual_ratio" in v1:
        settings["max_circle_residual_ratio"] = v1["max_circle_residual_ratio"]
    fitting = piston.get("fitting", {})
    if not isinstance(fitting, dict):
        raise ValueError("piston.fitting 须为 JSON 对象")
    invalid = fitting.keys() - settings.keys()
    if invalid:
        raise ValueError(f"piston.fitting 含未知参数 {', '.join(sorted(invalid))}")
    settings.update(fitting)
    return settings


def _validate_piston_fitting(settings):
    for field in ("min_depth_m", "max_depth_m", "plane_distance_threshold_mm"):
        value = settings[field]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"piston.fitting.{field} 须为有限正数")
    if settings["min_depth_m"] >= settings["max_depth_m"]:
        raise ValueError("piston.fitting.min_depth_m 须小于 max_depth_m")

    shrink = settings["legacy_box_shrink_ratio"]
    if type(shrink) not in (int, float) or not 0 <= shrink < 0.5:
        raise ValueError("piston.fitting.legacy_box_shrink_ratio 须大于等于 0 且小于 0.5")
    for field in ("min_depth_coverage", "min_plane_inlier_ratio", "max_circle_residual_ratio"):
        _validate_ratio(settings[field], f"piston.fitting.{field}", positive=field == "max_circle_residual_ratio")

    minimums = {
        "min_plane_points": 3, "ransac_sample_points": 3, "ransac_iterations": 1,
        "min_circle_hull_points": 3, "circle_direction_count": 4,
    }
    for field, minimum in minimums.items():
        if type(settings[field]) is not int or settings[field] < minimum:
            raise ValueError(f"piston.fitting.{field} 须为不小于 {minimum} 的整数")
    if settings["ransac_sample_points"] > settings["min_plane_points"]:
        raise ValueError("piston.fitting.ransac_sample_points 须小于等于 min_plane_points")


def load_config():
    try:
        if not SYSTEM_CONFIG_PATH.exists() and not TUNING_CONFIG_PATH.exists() and LEGACY_CONFIG_PATH.is_file():
            config = _read_config_file(LEGACY_CONFIG_PATH)
        else:
            config = _read_config_file(SYSTEM_CONFIG_PATH)
            tuning = _read_config_file(TUNING_CONFIG_PATH)
            for name, settings in tuning.items():
                shared = config.setdefault(name, {})
                if name not in TUNING_SECTIONS or not isinstance(settings, dict) or not isinstance(shared, dict):
                    raise ValueError(f"{TUNING_CONFIG_PATH.name} 中的栏目 {name} 无效")
                duplicates = shared.keys() & settings.keys()
                if duplicates:
                    raise ValueError(f"两个文件重复设置 {name} 下的参数 {', '.join(sorted(duplicates))}")
                shared.update(settings)
        _validate_config(config)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValueError(f"配置读取失败：{error}") from error
    return config


def _read_config_file(path):
    try:
        with path.open(encoding="utf-8") as stream:
            data = json.load(stream)
    except (OSError, ValueError) as error:
        raise ValueError(f"{path}：{error}") from error
    if not isinstance(data, dict):
        raise ValueError(f"{path} 须为 JSON 对象")
    return data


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
    tolerance = piston.get("radius_tolerance_percent")
    if tolerance is not None and (
        type(tolerance) not in (int, float) or not 0 < tolerance < 100
    ):
        raise ValueError("piston.radius_tolerance_percent 须大于 0、小于 100")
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

    v1 = config["vision_v1"]
    fitting = piston_fitting_settings(piston, v1)
    _validate_piston_fitting(fitting)
    piston["fitting"] = fitting
    piston.pop("min_depth_coverage", None)
    piston.pop("min_plane_inlier_ratio", None)
    v1.pop("max_circle_residual_ratio", None)
    if not isinstance(v1["profile_id"], str) or not v1["profile_id"].strip():
        raise ValueError("vision_v1.profile_id 须为非空字符串")
    if type(v1["require_conveyor_feedback"]) is not bool:
        raise ValueError("vision_v1.require_conveyor_feedback 须为布尔值")
    for field in ("detection_hz", "max_frame_age_ms"):
        if type(v1[field]) is not int or v1[field] <= 0:
            raise ValueError(f"vision_v1.{field} 须为正整数")
    stable = v1["stability"]
    for field in ("sample_count", "min_span_ms", "max_gap_ms"):
        if type(stable[field]) is not int or stable[field] <= 0:
            raise ValueError(f"vision_v1.stability.{field} 须为正整数")
    if stable["sample_count"] < 2 or stable["min_span_ms"] >= processing_timeout:
        raise ValueError("V1 静止窗口至少需要两帧且须小于单次处理预算")
    _validate_ratio(stable["min_iou"], "vision_v1.stability.min_iou", positive=True)
    for field in ("max_shift_px", "max_shift_m"):
        value = stable[field]
        if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"vision_v1.stability.{field} 须为有限正数")

    tag = config["tag"]
    _validate_ratio(tag.setdefault("min_slot_depth_coverage", 0.25), "tag.min_slot_depth_coverage")
    check_order = tag["check_order"]
    if not isinstance(check_order, list) or any(
        type(index) is not int or not 0 <= index < 18 for index in check_order
    ) or len(set(check_order)) != len(check_order) or not check_order:
        raise ValueError("tag.check_order 须为由 0 至 17 组成的非空列表，格号不能重复")

    display = config["display"]
    port = display["mjpeg_port"]
    if port is not None and (type(port) is not int or not 1 <= port <= 65535 or port == network["port"]):
        raise ValueError("display.mjpeg_port 须为独立的 TCP 端口或 null")
    if type(display["mjpeg_fps"]) is not int or display["mjpeg_fps"] <= 0:
        raise ValueError("display.mjpeg_fps 须为正整数")
    if display["remote_mode"] is not None and type(display["remote_mode"]) is not bool:
        raise ValueError("display.remote_mode 须为 true、false 或 null")
    if type(display["scale"]) not in (int, float) or not math.isfinite(display["scale"]) or display["scale"] <= 0:
        raise ValueError("display.scale 须为有限正数")
    if type(display["show_point_cloud"]) is not bool:
        raise ValueError("display.show_point_cloud 须为 true 或 false")


def _validate_ratio(value, field, *, positive=False):
    if type(value) not in (int, float) or not 0 <= value <= 1 or (positive and value == 0):
        raise ValueError(f"{field} 须为 0 至 1 的数值" + ("，且大于 0" if positive else ""))
