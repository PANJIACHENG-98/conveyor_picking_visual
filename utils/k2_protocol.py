# K2 V1 通信协议的共用定义
# 集中定义八个公共字段、已实现的任务编号与观察码。request 和 reply 负责构造标准请求和回复。
# decode 读取单条 UTF-8 JSON，检查报文大小、对象类型、重复字段和非有限数值。
# validate_request 检查协议版本、字段类型和批次 ID。request_signature 为服务端识别重复请求提供摘要。
# profile_summary 生成相机、标定及配置标识，并声明输出坐标系 head_end、米制单位和图像年龄上限。

"""K2 V1 wire format shared by the service and the commissioning client."""

import hashlib
import json
import math
from uuid import uuid4

from utils.config import PISTON_FITTING_DEFAULTS

FIELDS = {"protocol_version", "request_id", "task_code", "task_run_id", "action_status", "error_code", "message", "data"}
TASKS = (100, 101, 108, 109, 110)
OBSERVATIONS = {0: None, 1: "没有发现活塞", 2: "目标运动", 3: "深度或圆形轮廓质量不足",
                5: "候选关联不唯一", 6: "停带反馈未确认", 7: "活塞在操作区域外",
                11: "等待新的稳定帧", 12: "活塞实测半径超差"}


class K2Error(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def identifier(value):
    return isinstance(value, str) and bool(value.strip())


def number(value):
    return type(value) in (int, float) and (type(value) is int or math.isfinite(value))


def digest(value):
    canonical = json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def request_signature(req):
    data = req.get("data")
    if isinstance(data, dict):
        pct = data.get("size_tolerance_pct")
        if type(pct) is float and pct.is_integer():
            req = dict(req, data=dict(data, size_tolerance_pct=int(pct)))
    return digest(req)


def decode(parts):
    if len(parts) != 1 or len(parts[0]) > 1_048_576:
        raise ValueError("请求须为不超过 1 MiB 的单条 JSON")

    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("JSON 字段重名")
        return obj

    def finite(token):
        value = float(token)
        if not math.isfinite(value):
            raise ValueError("JSON 数值必须有限")
        return value

    obj = json.loads(parts[0].decode("utf-8"), object_pairs_hook=unique, parse_float=finite, parse_constant=finite)
    if not isinstance(obj, dict):
        raise ValueError("请求须为 JSON 对象")
    return obj


def request(task, data=None, run_id=None):
    return {"protocol_version": 1, "request_id": uuid4().hex, "task_code": task, "task_run_id": run_id,
            "action_status": None, "error_code": None, "message": None, "data": {} if data is None else data}


def reply(req, data=None, *, run_id=None, code=0, message=None):
    task = req.get("task_code")
    if task in (109, 110) and identifier(req.get("task_run_id")):
        run_id = req["task_run_id"]
    return {"protocol_version": 1, "request_id": req.get("request_id") if identifier(req.get("request_id")) else None,
            "task_code": task if type(task) is int else None, "task_run_id": run_id,
            "action_status": 1003 if code else 1002, "error_code": code, "message": message,
            "data": {} if data is None else data}


def require_fields(data, required=(), optional=()):
    if not set(required) <= data.keys() or data.keys() - set(required) - set(optional):
        raise K2Error(-1104, "任务字段缺失或包含未定义字段")


def validate_request(req):
    if "protocol_version" in req and type(req["protocol_version"]) is int and req["protocol_version"] != 1:
        raise K2Error(-1103, "协议版本不受支持")
    if (set(req) != FIELDS or type(req["protocol_version"]) is not int or not identifier(req["request_id"])
        or type(req["task_code"]) is not int or not isinstance(req["data"], dict)
        or any(req[k] is not None for k in ("action_status", "error_code", "message"))):
        raise K2Error(-1104, "V1 公共字段或类型无效")
    task, run = req["task_code"], req["task_run_id"]
    if task not in TASKS:
        raise K2Error(-1105, "当前版本未开放该任务")
    if (task in (109, 110) and not identifier(run)) or (task not in (109, 110) and run is not None):
        raise K2Error(-1104, "task_run_id 与任务不匹配")


def profile_summary(config, model_signature, *, calibration_valid=True):
    name = config["camera"]["active"]
    camera = config["camera"]["profiles"][name]
    camera_id = f"{name}:{camera['serial']}" if camera["serial"] else name
    v1 = config["vision_v1"]
    calibrated = calibration_valid and camera["T_head_camera"] is not None and camera["intrinsics"] is not None
    calibration = digest([camera_id, camera["intrinsics"], camera["T_head_camera"], "head_end"])[:16] if calibrated else None
    budget = config["network"]["processing_timeout_ms"]
    fitting = config["piston"]["fitting"]
    # Keep the existing revision when moving settings without changing the V1 detector.
    piston = {"nominal_radius_mm": config["piston"].get("nominal_radius_mm"),
              "min_depth_coverage": fitting["min_depth_coverage"],
              "min_plane_inlier_ratio": fitting["min_plane_inlier_ratio"]}
    if not number(piston["nominal_radius_mm"]):
        piston["nominal_radius_mm"] = None
    excluded = piston.keys() | {"max_circle_residual_ratio", "legacy_box_shrink_ratio"}
    overrides = {key: value for key, value in fitting.items()
                 if key not in excluded and value != PISTON_FITTING_DEFAULTS[key]}
    if overrides:
        piston["fitting"] = overrides
    v1_revision = dict(v1, max_circle_residual_ratio=fitting["max_circle_residual_ratio"])
    revision = digest(["piston-rim-bottom-center-v1", camera_id, camera, config["detection"], model_signature,
                       piston, v1_revision, budget, config["network"]["capture_timeout_ms"]])[:16]
    return {"profile_id": v1["profile_id"], "profile_revision": "cfg-" + revision, "camera_id": camera_id,
            "calibration_id": calibration, "frame_id": "head_end", "unit": "m",
            "max_frame_age_ms": v1["max_frame_age_ms"], "processing_timeout_ms": budget,
            "detection_hz": v1["detection_hz"]}
