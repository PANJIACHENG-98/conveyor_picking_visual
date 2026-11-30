"""Run the RGB-D vision service and reply to robot task requests."""

import traceback

import cv2
import zmq

from tasks.item_detect import load_item_model, run_item_task
from tasks.tag_detect import create_detector, run_tag_task
from utils.camera import RGBDCamera, WINDOW_RGBD
from utils.config import load_config
from utils.transform_utils import convert_task_result_to_end, load_hand_eye_transform_mm
from utils.vision_utils import TerminalKeyReader, is_remote_mode, make_rgbd_vis


class ZmqTaskServer:
    """Receive task 0 or 1 and reply with task, msg, xyz and radius."""

    def __init__(self, bind_address):
        self.socket = zmq.Context.instance().socket(zmq.REP)
        self.socket.setsockopt(zmq.LINGER, 0)
        try:
            self.socket.bind(bind_address)
        except BaseException:
            self.socket.close()
            raise
        print(f"[ZMQ] REP 已启动：{bind_address}")

    def recv_task_nonblocking(self):
        try:
            request = self.socket.recv_json(flags=zmq.NOBLOCK)
        except zmq.Again:
            return None
        except ValueError as error:
            print(f"[ZMQ] 请求解析失败：{error}")
            self.send_result(task="", msg="invalid_request")
            return None

        print(f"[ZMQ] 收到请求：{request}")
        if not isinstance(request, dict):
            self.send_result(task="", msg="invalid_request")
            return None
        task = str(request.get("task", ""))
        if task not in ("0", "1"):
            self.send_result(task=task, msg="invalid_task")
            return None
        return task

    def send_result(self, task, msg, xyz=None, r=None):
        payload = {
            "task": str(task),
            "msg": str(msg),
            "xyz": [float(value) for value in xyz] if xyz is not None else None,
            "radius": float(r) if r is not None else None,
        }
        self.socket.send_json(payload)
        print(f"[ZMQ] 已回复：{payload}")

    def close(self):
        self.socket.close()
        print("[ZMQ] REP 已关闭")


def main():
    config = load_config()
    camera_config = config["camera"]
    camera_name = camera_config["active"]
    profile = camera_config["profiles"][camera_name]
    network = config["network"]
    display = config["display"]
    detection = config["detection"]
    remote_mode = is_remote_mode(display["remote_mode"])
    show_cloud = display["show_point_cloud"]

    print(f"[INFO] 相机类型：{camera_name}，序列号：{profile['serial'] or '自动选择'}")
    print("[INFO] 运行模式：" + ("REMOTE，无窗口" if remote_mode else "LOCAL，显示窗口"))
    rt_cam_to_end = load_hand_eye_transform_mm(camera_config)
    if rt_cam_to_end is None:
        print("[WARN] 当前相机未配置手眼外参，机器人任务将回复 calibration_required")

    item_model = load_item_model(config=config)
    tag_detector = None
    first_frame = True
    task_server = ZmqTaskServer(f"tcp://{network['bind_host']}:{network['port']}")

    try:
        with RGBDCamera(camera_config) as camera, TerminalKeyReader(enabled=remote_mode) as terminal:
            while True:
                frame = camera.read(timeout_ms=5000 if first_frame else 1000)
                if frame is None:
                    if first_frame:
                        raise RuntimeError(f"{camera_name} 未收到首组对齐的彩色和深度帧")
                    continue

                if first_frame:
                    first_frame = False
                    print(f"[INFO] RGB shape：{frame.color.shape}，Depth shape：{frame.depth.shape}")
                    print(f"[INFO] Depth scale：{frame.depth_scale_m} m/unit")
                    print(f"[INFO] RGB camera K：\n{frame.camera_matrix}")
                    print(f"[INFO] RGB distortion：{frame.distortion}")
                    print("[INFO] 相机启动成功")
                    print("[INFO] 等待任务请求，task=0 检测工件，task=1 检测空位")

                if remote_mode:
                    if terminal.read_key() in ("q", "Q", "\x1b"):
                        break
                else:
                    cv2.imshow(WINDOW_RGBD, make_rgbd_vis(frame.color, frame.depth, display["scale"]))
                    if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                        break

                task = task_server.recv_task_nonblocking()
                if task is None:
                    continue
                if rt_cam_to_end is None:
                    task_server.send_result(task, "calibration_required")
                    continue

                print(f"[TASK] {task}")
                try:
                    if task == "0":
                        result = run_item_task(
                            item_model, frame, profile["item_roi"], detection,
                            remote_mode=remote_mode, show_cloud=show_cloud,
                        )
                    else:
                        if tag_detector is None:
                            try:
                                tag_detector = create_detector()
                            except Exception:
                                traceback.print_exc()
                                task_server.send_result(task, "tag_detector_error")
                                continue
                        result = run_tag_task(
                            frame, tag_detector, item_model, profile["tag_roi"],
                            detection, config["tag"]["check_order"],
                            remote_mode=remote_mode, show_cloud=show_cloud,
                        )
                    result = convert_task_result_to_end(result, rt_cam_to_end)
                except Exception:
                    traceback.print_exc()
                    task_server.send_result(task, "internal_error")
                    continue

                task_server.send_result(task, result["msg"], result["xyz"], result.get("radius"))
                print("[INFO] 等待下一次机器人端任务请求")
    finally:
        task_server.close()
        if not remote_mode:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
