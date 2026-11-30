"""Serve the existing workpiece and empty-slot tasks over ZeroMQ."""

from contextlib import ExitStack
import json
import math
import time
import traceback
from typing import NamedTuple, Optional
from uuid import uuid4

import cv2
import numpy as np
import zmq

from tasks.item_detect import load_item_model, run_item_task
from tasks.tag_detect import create_detector, run_tag_task
from utils.camera import RGBDCamera, WINDOW_RGBD
from utils.config import load_config
from utils.transform_utils import convert_task_result_to_end, load_hand_eye_transform_mm
from utils.vision_utils import TerminalKeyReader, is_remote_mode, make_rgbd_vis


OBSERVATION_CODES = {
    "ok": 0, "no_target": 1, "target_moving": 2, "no_valid_plane": 3, "radius_out_of_range": 3,
    "target_unstable": 3, "tag_incomplete": 3, "tag_plane_incomplete": 3,
    "tag_grid_center_missing": 3, "slot_unverified": 3, "no_empty_roi": 3,
    "tag_ambiguous": 5, "outside_roi": 7,
}
ERROR_CODES = {
    "unsupported_version": -1103, "invalid_request": -1104, "invalid_task": -1105,
    "camera_unavailable": -1106, "capture_failed": -1107, "tag_detector_error": -1108,
    "algorithm_error": -1108, "processing_timeout": -1109,
    "robot_not_stationary": -1113, "calibration_required": -1116, "internal_error": -1121,
}


class Request(NamedTuple):
    task: str
    request_id: Optional[str]
    deadline: float


class CameraReadError(RuntimeError):
    pass


def reject_nonfinite(value):
    raise ValueError(f"JSON 数值无效：{value}")


class ZmqTaskServer:
    def __init__(self, bind_address):
        self.boot_id = uuid4().hex
        self.socket = zmq.Context.instance().socket(zmq.REP)
        self.socket.setsockopt(zmq.LINGER, 0)
        try:
            self.socket.bind(bind_address)
        except BaseException:
            self.socket.close()
            raise
        print(f"[ZMQ] REP 已启动：{bind_address}")

    def recv_task_nonblocking(self, processing_timeout_ms):
        try:
            parts = self.socket.recv_multipart(flags=zmq.NOBLOCK)
        except zmq.Again:
            return None
        received_at = time.monotonic()
        if len(parts) != 1 or len(parts[0]) > 1_048_576:
            self.send_result("", {"msg": "invalid_request"})
            return None
        try:
            payload = json.loads(parts[0].decode("utf-8"), parse_constant=reject_nonfinite)
        except (ValueError, RecursionError):
            payload = None
        if not isinstance(payload, dict):
            self.send_result("", {"msg": "invalid_request"})
            return None

        task = payload.get("task")
        if type(task) is int:
            task = str(task)
        task = task if isinstance(task, str) and len(task) <= 32 else ""

        request_id = payload.get("request_id")
        if "request_id" in payload and (
            not isinstance(request_id, str) or not request_id.strip() or len(request_id) > 128
        ):
            self.send_result(task, {"msg": "invalid_request"})
            return None

        timeout = payload.get("timeout_ms", processing_timeout_ms)
        robot_stationary = payload.get("robot_stationary", True)
        if type(timeout) is not int or timeout <= 0 or type(robot_stationary) is not bool:
            error = "invalid_request"
        elif "protocol_version" in payload:
            error = "unsupported_version"
        elif task not in ("0", "1"):
            error = "invalid_task"
        elif not robot_stationary:
            error = "robot_not_stationary"
        else:
            timeout = min(timeout, processing_timeout_ms)
            return Request(task, request_id, received_at + timeout / 1000)

        self.send_result(task, {"msg": error}, request_id=request_id)
        return None

    def send_result(self, task, result, *, request_id=None, capture=None, camera_name=None):
        msg = result["msg"]
        if msg not in OBSERVATION_CODES and msg not in ERROR_CODES:
            msg = "internal_error"
        payload = {
            "task": task,
            "msg": msg,
            "xyz": result.get("xyz") if msg == "ok" else None,
            "radius": result.get("radius") if msg == "ok" else None,
        }
        error = ERROR_CODES.get(msg, 0)
        if request_id is not None:
            payload.update(
                request_id=request_id,
                server_boot_id=self.boot_id,
                action_status=1003 if error else 1002,
                error_code=error,
                observation_code=None if error else result.get("observation_code", OBSERVATION_CODES[msg]),
                usable=msg == "ok",
                capture={
                    "capture_id": uuid4().hex,
                    "camera_id": camera_name,
                    "frame_id": "robot_head",
                    "captured_at_unix_ms": None,
                    "frame_age_ms": max(0, int((time.monotonic() - capture.received_at) * 1000)),
                } if capture is not None else None,
                stationarity={
                    "object_stationary": result.get("object_stationary"),
                    "conveyor_stopped": None,
                },
                slot_id=result.get("slot_id") if msg == "ok" else None,
                nominal_radius_m=result.get("nominal_radius_m") if msg == "ok" else None,
                quality=result.get("quality") if msg == "ok" else None,
            )
        try:
            message = json.dumps(payload, allow_nan=False)
        except (ValueError, TypeError):
            print("[ERROR] 任务返回非有限或不可序列化的数据")
            self.send_result(task, {"msg": "internal_error"}, request_id=request_id)
            return
        self.socket.send_string(message)
        print(f"[ZMQ] task={task} request_id={request_id} msg={msg} error_code={error}")

    def close(self):
        self.socket.close()


def compare_piston_positions(first, previous, current, settings):
    """Return a failure status if association or stationarity fails."""
    match_a = previous["candidate"]
    match_b = current["candidate"]
    a = np.asarray(match_a["bbox_xyxy"])
    b = np.asarray(match_b["bbox_xyxy"])
    intersection = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    union = (a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - intersection
    if match_a["class_id"] != match_b["class_id"] or union <= 0 or intersection / union < settings["min_iou"]:
        return "target_unstable"

    initial_box = np.asarray(first["candidate"]["bbox_xyxy"])
    shift_px = np.linalg.norm((b[:2] + b[2:] - initial_box[:2] - initial_box[2:]) / 2)
    shift_m = np.linalg.norm(np.asarray(current["xyz"]) - np.asarray(first["xyz"]))
    if shift_px > settings["max_shift_px"] or shift_m > settings["max_shift_m"]:
        return "target_moving"
    return None


def observe(request, camera, config, item_model, tag_detector, remote_mode):
    """Use only frames acquired for this request, keeping task outputs in camera units."""
    profile = config["camera"]["profiles"][camera.name]
    piston = config["piston"]
    stationarity = piston["stationarity"] if request.task == "0" else None
    first_result = previous_result = None
    first_at = None
    samples = 0
    capture = None

    while True:
        remaining_ms = int((request.deadline - time.monotonic()) * 1000)
        if remaining_ms <= 0:
            return {"msg": "processing_timeout"}, capture

        try:
            new_capture = camera.read_capture(
                min(remaining_ms, config["network"]["capture_timeout_ms"]), fresh=True
            )
        except Exception as error:
            raise CameraReadError(str(error)) from error
        if new_capture is None:
            msg = "processing_timeout" if time.monotonic() >= request.deadline else "capture_failed"
            return {"msg": msg}, capture
        capture = new_capture
        if time.monotonic() >= request.deadline:
            return {"msg": "processing_timeout"}, capture

        if request.task == "1":
            result = run_tag_task(
                capture.frame, tag_detector, item_model, profile["tag_roi"],
                config["detection"], config["tag"]["check_order"], remote_mode=remote_mode,
                min_slot_depth_coverage=config["tag"]["min_slot_depth_coverage"],
            )
            return result, capture

        result = run_item_task(
            item_model, capture.frame, profile["item_roi"], config["detection"],
            remote_mode=remote_mode, piston=piston, save_debug=samples == 0,
        )
        if stationarity is None or (first_result is None and result["msg"] != "ok"):
            return result, capture
        if result["msg"] != "ok":
            return {"msg": "target_unstable"}, capture

        if first_result is None:
            first_result = result
            first_at = capture.received_at
        else:
            failure = compare_piston_positions(first_result, previous_result, result, stationarity)
            if failure:
                return {"msg": failure, "object_stationary": False if failure == "target_moving" else None}, capture

        previous_result = result
        samples += 1
        if (samples >= stationarity["sample_count"]
            and (capture.received_at - first_at) * 1000 >= stationarity["min_span_ms"]):
            result["object_stationary"] = True
            return result, capture


def close_camera(session):
    try:
        session.close()
    except Exception as error:
        print(f"[WARN] 关闭相机失败：{error}")


def main():
    config = load_config()
    camera_config = config["camera"]
    network = config["network"]
    display = config["display"]
    remote_mode = is_remote_mode(display["remote_mode"])
    rt_cam_to_end = load_hand_eye_transform_mm(camera_config)
    if rt_cam_to_end is None:
        print("[WARN] 当前相机未配置手眼外参，机器人任务将回复 calibration_required")

    item_model = load_item_model(config=config)
    tag_detector = None
    camera = None
    first_frame = True
    retry_at = 0.0
    server = ZmqTaskServer(f"tcp://{network['bind_host']}:{network['port']}")

    try:
        with ExitStack() as session, TerminalKeyReader(enabled=remote_mode) as terminal:
            while True:
                if remote_mode and terminal.read_key() in ("q", "Q", "\x1b"):
                    break

                request = server.recv_task_nonblocking(network["processing_timeout_ms"])
                if request is not None:
                    capture = None
                    if rt_cam_to_end is None:
                        result = {"msg": "calibration_required"}
                    elif camera is None:
                        result = {"msg": "camera_unavailable"}
                    else:
                        try:
                            if request.task == "1" and tag_detector is None:
                                tag_detector = create_detector()
                            result, capture = observe(request, camera, config, item_model, tag_detector, remote_mode)
                            if result["msg"] == "capture_failed" and capture is None:
                                close_camera(session)
                                camera = None
                                retry_at = time.monotonic() + 2
                            if result["msg"] == "ok":
                                point = result.get("xyz")
                                radius = result.get("radius")
                                if (
                                    point is None or len(point) != 3 or not all(map(math.isfinite, point))
                                    or (request.task == "0" and (
                                        radius is None or not math.isfinite(radius) or radius <= 0
                                    ))
                                ):
                                    raise ValueError("算法返回无效坐标或半径")
                                result.update(convert_task_result_to_end(result, rt_cam_to_end))
                        except CameraReadError:
                            traceback.print_exc()
                            result = {"msg": "capture_failed"}
                            close_camera(session)
                            camera = None
                            retry_at = time.monotonic() + 2
                        except Exception:
                            traceback.print_exc()
                            error = "tag_detector_error" if request.task == "1" and tag_detector is None else "algorithm_error"
                            result = {"msg": error}

                    if time.monotonic() >= request.deadline:
                        result = {"msg": "processing_timeout"}
                    server.send_result(request.task, result, request_id=request.request_id,
                                       capture=capture, camera_name=camera_config["active"])

                if camera is None and time.monotonic() >= retry_at:
                    try:
                        camera = session.enter_context(RGBDCamera(camera_config))
                        first_frame = True
                    except Exception as error:
                        print(f"[WARN] 相机未就绪：{error}")
                        retry_at = time.monotonic() + 2

                if camera is not None and (first_frame or not remote_mode):
                    try:
                        frame = camera.read(timeout_ms=50)
                    except Exception as error:
                        print(f"[WARN] 相机预览失败：{error}")
                        close_camera(session)
                        camera = None
                        retry_at = time.monotonic() + 2
                        continue
                    if frame is not None:
                        if first_frame:
                            first_frame = False
                            print(f"[INFO] {camera.name} RGB={frame.color.shape} Depth={frame.depth.shape}")
                            print("[INFO] 相机启动成功")
                        if not remote_mode:
                            cv2.imshow(WINDOW_RGBD, make_rgbd_vis(frame.color, frame.depth, display["scale"]))
                elif request is None:
                    server.socket.poll(timeout=25)

                if not remote_mode and (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                    break
    finally:
        server.close()
        if not remote_mode:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
