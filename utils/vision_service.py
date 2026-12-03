# 检测批次与后台执行管理
# 接收采集线程传入的最新 RGB-D 帧。检测线程按配置频率取新帧，同一时间仅有一个活动批次。
# 管理单次检测和连续批次的启动、查询与停止，并在发布前核对当前批次。
# 查询按 after_frame_seq 区分新旧观测，并在生成回复时计算图像年龄。相机故障和超时通过错误码返回。
# 根据 request_id 处理重试和冲突，并缓存最近的请求和源帧诊断，供任务 100 查询。

"""Own one detector, its current run and the newest RGB-D frame."""

from collections import OrderedDict
from dataclasses import dataclass, field
import json
import logging
import math
from threading import Condition, Thread
import time
from uuid import uuid4

from utils import k2_protocol as k2


LOG = logging.getLogger("vision")
HISTORY_SIZE = 512
LEGACY_PREVIEW_HOLD_S = 3.0


@dataclass
class Processed:
    data: dict
    message: str = None
    debug: dict = field(default_factory=dict)
    image: object = None
    waiting: bool = False


@dataclass
class Run:
    run_id: str
    task: object
    params: dict
    continuous: bool
    started: float
    budget: float
    seq: int
    tracker: object = None
    latest: object = None
    fault: object = None
    processing_since: float = None
    last_started: float = None
    preview_target_id: str = None
    preview_replacement: tuple = (None, 0)


def remember(cache, key, value):
    cache[key] = value
    cache.move_to_end(key)
    if len(cache) > HISTORY_SIZE:
        cache.popitem(last=False)


class VisionService:
    def __init__(self, config, profile, process, *, model_ready=True, legacy_calibration_valid=True):
        self.config, self.profile, self.process = config, profile, process
        self.model_ready = model_ready
        self.legacy_calibration_valid = legacy_calibration_valid
        self.boot_id = uuid4().hex
        self.changed = Condition()
        self.stopping = False
        self.seq = 0
        self.capture = None
        self.camera_error = k2.K2Error(-1106, "相机未就绪")
        self.active = None
        self.last_run_id = None
        self.single_preview = None
        self.frame_history = OrderedDict()
        self.request_history = OrderedDict()
        self.read_ids = OrderedDict()
        self.lifecycle = {}
        self.worker = Thread(target=self._detect, name="vision-detector", daemon=True)
        self.worker.start()

    def captured(self, capture):
        with self.changed:
            if self.capture is not None and (
                capture.captured_at <= self.capture.captured_at
                or any(new <= old for new, old in zip(capture.source_times, self.capture.source_times))
            ):
                return
            self.seq += 1
            self.capture, self.camera_error = capture, None
            self.changed.notify_all()

    def camera_failed(self, error):
        with self.changed:
            self.capture, self.camera_error = None, error
            self.last_run_id = self.single_preview = None
            if self.active and not self.active.fault:
                self.active.fault = error
            self.changed.notify_all()

    def close(self):
        with self.changed:
            self.stopping = True
            self.active = None
            self.changed.notify_all()
        self.worker.join(timeout=1)

    def preview(self):
        with self.changed:
            run = self.active
            if run and run.latest and not run.fault:
                seq, captured, result = run.latest
                if result.image is not None and (time.monotonic() - captured) * 1000 <= self.profile["max_frame_age_ms"]:
                    return (run.run_id, seq, result.data.get("observation_code"), False), result.image
            if not run and self.single_preview:
                expires_at, view = self.single_preview
                if expires_at is None or time.monotonic() < expires_at:
                    return view
                self.single_preview = None
            if self.capture is not None:
                return (run.run_id if run else None, self.seq, None, False), self.capture.frame.color
            return None

    def _detect(self):
        while True:
            with self.changed:
                while True:
                    if self.stopping:
                        return
                    run = self.active
                    now = time.monotonic()
                    if (run and not run.fault and self.capture is not None and self.seq > run.seq
                        and self.capture.captured_at >= run.started
                        and (run.continuous or not run.latest or run.latest[2].waiting)):
                        interval = 1 / self.config["vision_v1"]["detection_hz"] if run.task == 101 else 0
                        delay = 0 if run.last_started is None else run.last_started + interval - now
                        if delay <= 0:
                            seq, capture = self.seq, self.capture
                            run.seq, run.processing_since = seq, now
                            break
                        self.changed.wait(delay)
                    else:
                        self.changed.wait()
            try:
                result = self.process(run, capture)
                error = None
            except Exception as exc:
                LOG.exception("检测异常 run=%s frame=%s", run.run_id, seq)
                error = k2.K2Error(-1108, f"算法异常：{exc}")
            finished = time.monotonic()
            with self.changed:
                if self.active is not run or run.fault:
                    continue
                elapsed = finished - now
                if elapsed > run.budget:
                    error = k2.K2Error(-1109, "检测处理超时")
                if error:
                    run.fault = error
                else:
                    run.latest = (seq, capture.captured_at, result)
                    if run.task == 101 and (finished - capture.captured_at) * 1000 > self.profile["max_frame_age_ms"]:
                        run.tracker = None
                if run.task == 101:
                    details = {"frame_seq": seq, "source_ids": capture.source_ids, "source_time_s": capture.source_time,
                               "source_times_s": capture.source_times,
                               "captured_monotonic_s": capture.captured_at, "processing_ms": round(elapsed * 1000, 2),
                               "frame_age_ms": math.ceil((finished - capture.captured_at) * 1000),
                               "detection_hz": None if run.last_started is None else round(1 / (now - run.last_started), 2)}
                    if error:
                        details["raw_code"] = str(error)
                    else:
                        details.update(result.debug, observation_code=result.data["observation_code"])
                    remember(self.frame_history, (run.run_id, seq), details)
                    LOG.info("run=%s frame=%s", run.run_id, json.dumps(details, ensure_ascii=False))
                run.last_started, run.processing_since = now, None
                self.changed.notify_all()

    def _start(self, task, params, continuous, budget):
        with self.changed:
            if self.active:
                raise k2.K2Error(-1114, "已有检测批次，请先停止")
            if self.camera_error:
                raise self.camera_error
            if not self.model_ready:
                raise k2.K2Error(-1108, "检测模型未就绪")
            run = Run(f"{self.boot_id}-{uuid4().hex}", task, dict(params), continuous,
                      time.monotonic(), budget, self.seq)
            self.active = run
            self.single_preview = None
            self.last_run_id = run.run_id
            LOG.info("start run=%s task=%s profile=%s params=%s", run.run_id, task, self.profile, params)
            self.changed.notify_all()
            return run

    def _end(self, run):
        with self.changed:
            if self.active is run:
                self.active = None
                self.changed.notify_all()

    def _single(self, run):
        deadline = run.started + run.budget
        with self.changed:
            try:
                while True:
                    if run.fault:
                        raise run.fault
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        if run.task == 101 and run.latest and run.latest[2].waiting and run.processing_since is None:
                            break
                        raise k2.K2Error(-1109, "单次观察处理超时")
                    if self.active is not run:
                        raise k2.K2Error(-1113, "批次已失效")
                    if run.latest and not run.latest[2].waiting:
                        break
                    self.changed.wait(remaining)
                seq, _, result = run.latest
                if result.image is not None:
                    code = result.data.get("observation_code", result.data.get("msg"))
                    # Keep the V1 snapshot until the next run. Protocol frame age is independent.
                    expires_at = None if run.task == 101 else time.monotonic() + LEGACY_PREVIEW_HOLD_S
                    self.single_preview = (
                        expires_at,
                        ((run.run_id, seq, code, True), result.image),
                    )
                return run.latest
            finally:
                self._end(run)

    def legacy(self, task, budget):
        if not self.legacy_calibration_valid:
            raise k2.K2Error(-1116, "缺少有效的手眼外参")
        piston = self.config["piston"]
        if task == "0" and (piston.get("nominal_radius_mm") is not None or
                           piston.get("radius_tolerance_percent") is not None) and not self._nominal_valid():
            raise k2.K2Error(-1104, "活塞先验半径无效")
        run = self._start(task, {}, False, budget)
        _, captured, result = self._single(run)
        return result.data, captured

    def _status(self, data):
        k2.require_fields(data, optional=("debug_query",))
        with self.changed:
            active = self.active
            result = {"service_ready": self.model_ready and self.camera_error is None and
                      self.profile["calibration_id"] is not None and self._nominal_valid(),
                      "server_boot_id": self.boot_id, "tasks": list(k2.TASKS), "profiles": [self.profile],
                      "run_status": (1003 if active.fault else 1001) if active else 1000}
            if "debug_query" not in data:
                return result, None
            query = data["debug_query"]
            if not isinstance(query, dict):
                raise k2.K2Error(-1104, "debug_query 格式错误")
            if set(query) == {"request_id"} and k2.identifier(query["request_id"]):
                debug = self.request_history.get(query["request_id"])
                if debug:
                    frame = self.frame_history.get((debug["task_run_id"], debug["frame_seq"]))
                    if frame:
                        debug = {**frame, **debug}
            elif (set(query) == {"task_run_id", "frame_seq"} and k2.identifier(query["task_run_id"])
                  and type(query["frame_seq"]) is int and query["frame_seq"] > 0):
                debug = self.frame_history.get((query["task_run_id"], query["frame_seq"]))
            else:
                raise k2.K2Error(-1104, "诊断须指定 request_id 或批次与源帧号")
            result["debug"] = debug
            return result, None if debug is not None else "诊断记录未保留"

    def _nominal_valid(self):
        radius = self.config["piston"].get("nominal_radius_mm")
        try:
            return k2.number(radius) and 0 < radius / 1000 < math.inf
        except OverflowError:
            return False

    def _validate_start(self, task, data):
        required = ["profile_id", "profile_revision", "pose_revision", "size_tolerance_pct"]
        if task == 108:
            if type(data.get("detector_task_code")) is not int:
                raise k2.K2Error(-1104, "须指定整数 detector_task_code")
            if data["detector_task_code"] != 101:
                raise k2.K2Error(-1105, "当前仅开放 101 连续检测")
            required.append("detector_task_code")
        optional = ("observation_mode", "conveyor_id")
        if task == 101:
            optional += ("save_point_cloud",)
        k2.require_fields(data, required, optional)
        if "save_point_cloud" in data and type(data["save_point_cloud"]) is not bool:
            raise k2.K2Error(-1104, "save_point_cloud 须为布尔值")
        if not all(k2.identifier(data[key]) for key in ("profile_id", "profile_revision", "pose_revision")):
            raise k2.K2Error(-1104, "profile 和 pose 的标识须为非空字符串")
        if "conveyor_id" in data and not k2.identifier(data["conveyor_id"]):
            raise k2.K2Error(-1104, "conveyor_id 无效")
        if data.get("observation_mode", "stationary_manipulation") != "stationary_manipulation":
            raise k2.K2Error(-1104, "活塞任务仅支持静止观察")
        if any(data[k] != self.profile[k] for k in ("profile_id", "profile_revision")):
            raise k2.K2Error(-1113, "视觉配置或版本不匹配")
        if not self.profile["calibration_id"]:
            raise k2.K2Error(-1116, "相机的标定内参或手眼外参缺失")
        if not self._nominal_valid() or not k2.number(data["size_tolerance_pct"]) or data["size_tolerance_pct"] < 0:
            raise k2.K2Error(-1104, "活塞先验半径或允许偏差无效")

    def _observation(self, req, run_id, latest, after=None):
        seq, age, code, targets, message = None, None, 11, [], k2.OBSERVATIONS[11]
        if latest:
            seq, captured, result = latest
            age = max(0, math.ceil((time.monotonic() - captured) * 1000))
            if age > self.profile["max_frame_age_ms"]:
                raise k2.K2Error(-1112, "源图已过期")
            if after is None or seq > after:
                code, targets = result.data["observation_code"], result.data["targets"]
                message = result.message
        return k2.reply(req, {"frame_seq": seq, "frame_age_ms": age, "observation_code": code, "targets": targets},
                        run_id=run_id, message=message)

    def _dispatch(self, req):
        task, data = req["task_code"], req["data"]
        if task == 100:
            info, message = self._status(data)
            return k2.reply(req, info, message=message)
        if task in (101, 108):
            self._validate_start(task, data)
            run = self._start(101, data, task == 108, self.profile["processing_timeout_ms"] / 1000)
            if task == 108:
                return k2.reply(req, {"run_status": 1001}, run_id=run.run_id)
            return self._observation(req, run.run_id, self._single(run))
        k2.require_fields(data, ("after_frame_seq",) if task == 109 else ())
        after = data.get("after_frame_seq")
        if after is not None and (type(after) is not int or after < 0):
            raise k2.K2Error(-1104, "after_frame_seq 须为非负整数或 null")
        with self.changed:
            run = self.active
            if run is None or not run.continuous or run.run_id != req["task_run_id"]:
                raise k2.K2Error(-1113, "批次已失效或与请求不匹配")
            if task == 110:
                self._end(run)
                return k2.reply(req, {"run_status": 1004})
            if run.fault:
                raise run.fault
            started = run.processing_since if run.latest else run.started
            if started is not None and time.monotonic() - started >= run.budget:
                run.fault = k2.K2Error(-1109, "检测处理超时")
            if run.fault:
                raise run.fault
            return self._observation(req, run.run_id, run.latest, after)

    def _replay(self, req, entry):
        _, result, at = entry
        task, run_id = req["task_code"], result["task_run_id"]
        if result["error_code"] or task == 110:
            return result
        if self.last_run_id != run_id or (task == 108 and (not self.active or self.active.run_id != run_id)):
            raise k2.K2Error(-1113, "原批次已失效")
        if task == 108 and self.active.fault:
            raise self.active.fault
        if task == 101:
            data = result["data"]
            age = data["frame_age_ms"] + math.ceil((time.monotonic() - at) * 1000)
            if age > self.profile["max_frame_age_ms"] or self.camera_error:
                raise k2.K2Error(-1112, "原观察已失效")
            return dict(result, data=dict(data, frame_age_ms=age))
        return result

    def handle(self, req):
        # The REP owner serializes dispatch and request-id bookkeeping.
        rid = req.get("request_id")
        prior = None
        signature = k2.request_signature(req)
        try:
            if k2.identifier(rid):
                prior = self.lifecycle.get(rid)
                old_signature = prior[0] if prior else self.read_ids.get(rid)
                if old_signature is not None and signature != old_signature:
                    raise k2.K2Error(-1115, "相同 request_id 的请求内容冲突")
            k2.validate_request(req)
            result = self._replay(req, prior) if prior else self._dispatch(req)
        except k2.K2Error as exc:
            result = k2.reply(req, code=exc.code, message=str(exc))
        except Exception:
            LOG.exception("未处理的 V1 请求异常")
            result = k2.reply(req, code=-1121, message="视觉服务内部异常")
        if k2.identifier(rid) and result["error_code"] != -1115:
            if prior is None and result["task_code"] in (101, 108, 110):
                self.lifecycle[rid] = (signature, result, time.monotonic())
            elif not prior:
                remember(self.read_ids, rid, signature)
            diag = {k: result[k] for k in ("request_id", "task_code", "task_run_id", "action_status", "error_code", "message")}
            diag["frame_seq"] = result["data"].get("frame_seq")
            if result["error_code"]:
                diag["raw_code"] = result["message"]
            remember(self.request_history, rid, diag)
            LOG.info("request=%s", json.dumps(diag, ensure_ascii=False))
        elif result["error_code"] == -1115:
            LOG.warning("request_id 冲突 request_id=%r task=%r", rid, result["task_code"])
        return result
