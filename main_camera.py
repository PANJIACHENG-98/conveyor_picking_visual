# Jetson 视觉服务入口
# 从 config/system_config.json 读取相机、标定、模型和端口，从 config/tuning_config.json 读取检测参数。
# 采集线程持续更新最新的 RGB-D 帧。ZeroMQ REP 接收机器人请求，根据协议字段分派到后台检测。
# 旧任务 0 定位活塞，旧任务 1 查找料盒空位。K2 V1 支持状态查询、单次活塞观察和连续检测。
# 视觉端应用 T_head_camera，机器人收到的是头部末端坐标，单位为米。
# 相机读取失败后会重连。彩色或标注图通过独立的 HTTP MJPEG 接口预览。

"""Serve legacy piston/slot observations and the K2 V1 protocol on one REP socket."""

import hashlib
import json
import logging
from threading import Event, Thread
import time
from uuid import uuid4

import cv2
import zmq

from tasks.item_detect import bottom_center_distance_squared, load_item_model, run_item_task
from tasks.piston_tracking import PistonTracker
from tasks.tag_detect import create_detector, run_tag_task
from utils import k2_protocol as k2
from utils.camera import RGBDCamera, WINDOW_RGBD, calibrated_intrinsics
from utils.config import load_config
from utils.mjpeg import MjpegPreview
from utils.point_cloud_debug import save_selected_piston_clouds
from utils.transform_utils import camera_xyz_to_end_xyz, load_hand_eye_transform_mm
from utils.vision_service import Processed, VisionService
from utils.vision_utils import TerminalKeyReader, is_remote_mode, make_rgbd_vis


LOG = logging.getLogger("vision")
LEGACY_OBSERVATIONS = {
    "ok": 0, "no_target": 1, "target_moving": 2, "no_valid_plane": 3, "radius_out_of_range": 3,
    "target_unstable": 3, "tag_incomplete": 3, "tag_plane_incomplete": 3,
    "tag_grid_center_missing": 3, "slot_unverified": 3, "no_empty_roi": 3,
    "tag_ambiguous": 5, "outside_roi": 7,
}
LEGACY_ERRORS = {
    -1104: "invalid_request", -1105: "invalid_task", -1106: "camera_unavailable", -1107: "capture_failed",
    -1108: "algorithm_error", -1109: "processing_timeout", -1113: "robot_not_stationary", -1114: "service_busy",
    -1116: "calibration_required", -1121: "internal_error",
}

PREVIEW_REPLACEMENT_FRAMES = 3


def select_preview_target(run, ranked_ids):
    """Keep the highlight on a valid target until a replacement is confirmed."""
    first = ranked_ids[0] if ranked_ids else None
    if run.preview_target_id is None:
        run.preview_target_id = first
    if first is None or run.preview_target_id in ranked_ids:
        run.preview_replacement = (None, 0)
        return run.preview_target_id if first is not None else None

    challenger, count = run.preview_replacement
    count = count + 1 if challenger == first else 1
    if count < PREVIEW_REPLACEMENT_FRAMES:
        run.preview_replacement = (first, count)
        return None
    run.preview_target_id = first
    run.preview_replacement = (None, 0)
    return first


class Detectors:
    def __init__(self, config, model, transform):
        self.config, self.model, self.transform = config, model, transform
        self.camera = config["camera"]["profiles"][config["camera"]["active"]]
        self.tag_detector = None

    def __call__(self, run, capture):
        if run.task == 101:
            return self.pistons(run, capture)
        config, images = self.config, []
        if run.task == "1":
            if self.tag_detector is None:
                self.tag_detector = create_detector()
            result = run_tag_task(capture.frame, self.tag_detector, self.model, self.camera["tag_roi"],
                                  config["detection"], config["tag"]["check_order"], remote_mode=True,
                                  min_slot_depth_coverage=config["tag"]["min_slot_depth_coverage"], on_image=images.append)
        else:
            result = run_item_task(self.model, capture.frame, self.camera["item_roi"], config["detection"],
                                   remote_mode=True, piston=config["piston"], save_debug=run.tracker is None,
                                   on_image=images.append)
            settings = config["piston"]["stationarity"]
            if settings is not None:
                if result["msg"] == "ok":
                    if run.tracker is None:
                        run.tracker = PistonTracker(dict(settings, max_gap_ms=run.budget * 1000))
                    _, code, evidence = run.tracker.update([result], capture.source_time, capture.captured_at)
                    if code == 2:
                        result = {"msg": "target_moving", "object_stationary": False}
                    elif evidence[0].get("target_id") != "piston-1":
                        result = {"msg": "target_unstable"}
                    elif code == 11:
                        return Processed(result, waiting=True)
                    else:
                        result["object_stationary"] = True
                elif run.tracker:
                    result = {"msg": "target_unstable"}
        if result["msg"] == "ok":
            result["xyz"] = self.position(result["xyz"])
        return Processed(result, image=images[-1] if images else None)

    def position(self, xyz):
        if not isinstance(xyz, list) or len(xyz) != 3 or not all(k2.number(n) for n in xyz):
            raise ValueError("算法返回无效三维坐标")
        return camera_xyz_to_end_xyz(xyz, self.transform)

    def pistons(self, run, capture):
        v1 = self.config["vision_v1"]
        save_cloud = not run.continuous and run.params.get("save_point_cloud", True)
        result = run_item_task(self.model, capture.frame, self.camera["item_roi"], self.config["detection"],
                               remote_mode=True, piston=self.config["piston"], save_debug=False,
                               v1_tolerance_pct=run.params["size_tolerance_pct"],
                               include_plane_clouds=save_cloud)
        if run.tracker is None:
            run.tracker = PistonTracker(v1["stability"])
            run.preview_target_id = None
            run.preview_replacement = (None, 0)
        valid, code, evidence = run.tracker.update(result["candidates"], capture.source_time, capture.captured_at)
        if not result["candidates"]:
            code = {"no_target": 1, "outside_roi": 7, "no_valid_plane": 3, "radius_out_of_range": 12}[result["msg"]]
        if v1["require_conveyor_feedback"]:
            # No conveyor I/O source is connected to this deployment.
            code = 6
        targets, debug = [], {"size_checks": result["checks"], "stability": evidence, "conveyor_stopped": None}
        preferred = None
        preview_target_id = None
        if code == 0:
            image = result["image"]
            ranked = sorted(valid, key=lambda match: (
                bottom_center_distance_squared(match[1]["candidate"], image.shape), match[0],
            ))
            ranked_ids = [name for name, _ in ranked]
            preview_target_id = select_preview_target(run, ranked_ids) if run.continuous else ranked_ids[0]
            for name, candidate in ranked:
                targets.append({"target_id": name, "position_m": self.position(candidate["xyz"]),
                                "orientation_xyzw": None, "radius_m": candidate["radius"]})
                left, top, right, bottom = map(round, candidate["candidate"]["bbox_xyxy"])
                selected = name == preview_target_id
                color = (0, 0, 255) if selected else (0, 255, 255)
                status = "SELECTED" if selected else "READY"
                if selected:
                    cv2.rectangle(image, (left, top), (right, bottom), color, 3)
                    preferred = (name, candidate)
                cv2.putText(image, f"{status} {name}", (left, bottom), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        elif run.continuous:
            run.preview_replacement = (None, 0)
        debug["preferred_target_id"] = targets[0]["target_id"] if targets else None
        debug["preview_selected_target_id"] = preview_target_id
        if save_cloud:
            debug["point_cloud_dir"] = None
            if preferred is not None:
                try:
                    directory = save_selected_piston_clouds(run.run_id, run.seq, *preferred)
                    debug["point_cloud_dir"] = str(directory)
                except (OSError, RuntimeError) as exc:
                    debug["point_cloud_error"] = str(exc)
                    LOG.warning("点云保存失败 run=%s frame=%s：%s", run.run_id, run.seq, exc)
        message = (result["message"] if code == 3 else None) or k2.OBSERVATIONS[code]
        return Processed({"observation_code": code, "targets": targets}, message, debug,
                         result["image"], waiting=code == 11)


def legacy_request(service, req):
    task = req.get("task")
    if type(task) is int:
        task = str(task)
    task = task if isinstance(task, str) and len(task) <= 32 else ""
    rid = req.get("request_id")
    budget = service.config["network"]["processing_timeout_ms"]
    timeout = req.get("timeout_ms", budget)
    stationary = req.get("robot_stationary", True)
    captured, error = None, 0
    try:
        if "request_id" in req and (not k2.identifier(rid) or len(rid) > 128):
            rid = None
            raise k2.K2Error(-1104, "request_id 无效")
        if type(timeout) is not int or timeout <= 0 or type(stationary) is not bool:
            raise k2.K2Error(-1104, "旧任务参数无效")
        if task not in ("0", "1"):
            raise k2.K2Error(-1105, "旧任务无效")
        if not stationary:
            raise k2.K2Error(-1113, "机器人未停稳")
        result, captured = service.legacy(task, min(budget, timeout) / 1000)
    except k2.K2Error as exc:
        error = exc.code
        result = {"msg": LEGACY_ERRORS[error]}
    msg = result["msg"]
    payload = {"task": task, "msg": msg, "xyz": result.get("xyz") if msg == "ok" else None,
               "radius": result.get("radius") if msg == "ok" else None}
    if rid is not None:
        payload.update(request_id=rid, server_boot_id=service.boot_id, action_status=1003 if error else 1002,
                       error_code=error, observation_code=None if error else result.get("observation_code", LEGACY_OBSERVATIONS[msg]),
                       usable=msg == "ok", capture=None if captured is None else {
                           "capture_id": uuid4().hex, "camera_id": service.config["camera"]["active"],
                           "frame_id": "robot_head", "captured_at_unix_ms": None,
                           "frame_age_ms": max(0, int((time.monotonic() - captured) * 1000))},
                       stationarity={"object_stationary": result.get("object_stationary"), "conveyor_stopped": None},
                       slot_id=result.get("slot_id"), nominal_radius_m=result.get("nominal_radius_m"), quality=result.get("quality"))
    LOG.info("legacy task=%s request_id=%s msg=%s", task, rid, msg)
    return payload


def wire_reply(service, parts):
    try:
        req = k2.decode(parts)
    except (ValueError, RecursionError) as exc:
        return k2.reply({}, code=-1104, message=str(exc))
    # A damaged V1 request must never be executed through a legacy fallback.
    if "task" in req and not req.keys() & (k2.FIELDS - {"request_id"}):
        return legacy_request(service, req)
    return service.handle(req)


def capture_loop(service, stop):
    config = service.config
    while not stop.is_set():
        opened = False
        try:
            with RGBDCamera(config["camera"]) as camera:
                opened = True
                first, count, measured_at = True, 0, time.monotonic()
                while not stop.is_set():
                    capture = camera.read_capture(config["network"]["capture_timeout_ms"], fresh=True)
                    if capture is None:
                        raise RuntimeError("等待新的对齐帧超时")
                    service.captured(capture)
                    if first:
                        LOG.info("%s RGB=%s Depth=%s", camera.name, capture.frame.color.shape, capture.frame.depth.shape)
                        print("[INFO] 相机启动成功", flush=True)
                        first = False
                    count += 1
                    elapsed = time.monotonic() - measured_at
                    if elapsed >= 30:
                        LOG.info("capture_fps=%.2f", count / elapsed)
                        measured_at, count = time.monotonic(), 0
        except Exception as exc:
            error = k2.K2Error(-1107 if opened else -1106, f"{'取图失败' if opened else '相机未就绪'}：{exc}")
            service.camera_failed(error)
            LOG.warning("%s", error)
            stop.wait(2)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config()
    network, display = config["network"], config["display"]
    LOG.info("活塞拟合参数 %s", json.dumps(config["piston"]["fitting"], ensure_ascii=False))
    remote = is_remote_mode(display["remote_mode"])
    camera = config["camera"]
    transform, intrinsics = None, None
    try:
        transform = load_hand_eye_transform_mm(camera)
        intrinsics = calibrated_intrinsics(camera["profiles"][camera["active"]]["intrinsics"], camera["active"])
    except (KeyError, ValueError, TypeError) as exc:
        LOG.warning("相机标定无效：%s", exc)
    signature = model = None
    try:
        model = load_item_model(config=config)
        digest = hashlib.sha256()
        with model.vision_weights_path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        signature = [model.vision_weights_path.name, digest.hexdigest()]
    except Exception:
        model = None
        LOG.exception("模型加载失败")
    profile = k2.profile_summary(config, signature, calibration_valid=transform is not None and intrinsics is not None)
    service = VisionService(config, profile, Detectors(config, model, transform),
                            model_ready=model is not None, legacy_calibration_valid=transform is not None)
    socket = zmq.Context.instance().socket(zmq.REP)
    socket.setsockopt(zmq.LINGER, 0)
    stop, preview = Event(), None
    reader = Thread(target=capture_loop, args=(service, stop), daemon=True, name="vision-capture")
    try:
        socket.bind(f"tcp://{network['bind_host']}:{network['port']}")
        LOG.info("ZMQ REP 端口 %s", network["port"])
        if display["mjpeg_port"] is not None:
            try:
                host = network["bind_host"]
                preview = MjpegPreview("" if host == "*" else host, display["mjpeg_port"], display["mjpeg_fps"], service.preview)
                LOG.info("MJPEG 端口 %s 路径 /stream.mjpg", display["mjpeg_port"])
            except OSError as exc:
                LOG.warning("预览监听失败：%s", exc)
        reader.start()
        with TerminalKeyReader(enabled=remote) as terminal:
            while True:
                if socket.poll(25, zmq.POLLIN):
                    req = socket.recv_multipart()
                    try:
                        answer = wire_reply(service, req)
                        body = json.dumps(answer, allow_nan=False).encode()
                        if len(body) > 1_048_576:
                            raise ValueError("回复超出 1 MiB")
                    except Exception:
                        LOG.exception("回复失败")
                        body = json.dumps(k2.reply({}, code=-1121, message="回复生成失败")).encode()
                    socket.send(body)
                if remote:
                    if terminal.read_key() in ("q", "Q", "\x1b"):
                        break
                else:
                    with service.changed:
                        capture = service.capture
                    if capture is not None:
                        cv2.imshow(WINDOW_RGBD, make_rgbd_vis(capture.frame.color, capture.frame.depth, display["scale"]))
                        view = service.preview()
                        if view is not None:
                            cv2.imshow("Vision Result", view[1])
                    if cv2.waitKey(1) & 0xff in (27, ord("q")):
                        break
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        socket.close()
        service.close()
        if preview:
            preview.close()
        if reader.is_alive():
            reader.join(timeout=2)
        if not remote:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
