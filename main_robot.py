"""Send vision requests from an interactive robot test client."""

import math
from uuid import uuid4

import zmq

from utils.config import load_config


class VisionTaskClient:
    def __init__(self, server_address, timeout_ms=None):
        self.server_address = server_address
        self.timeout_ms = load_config()["network"]["timeout_ms"] if timeout_ms is None else timeout_ms
        self.socket = None
        self.connect()

    def connect(self):
        self.close()
        socket = zmq.Context.instance().socket(zmq.REQ)
        socket.setsockopt(zmq.LINGER, 0)
        try:
            socket.connect(self.server_address)
        except BaseException:
            socket.close()
            raise
        self.socket = socket
        print(f"[ZMQ] REQ 已连接：{self.server_address}")

    def request(self, task):
        payload = {"task": str(task), "request_id": uuid4().hex}
        print(f"[SEND] {payload}")
        self.socket.send_json(payload)
        if not self.socket.poll(self.timeout_ms, zmq.POLLIN):
            print(f"[ERROR] 等待视觉结果超时：{self.timeout_ms / 1000:.1f} 秒")
            # REQ 必须收到回复才能再次发送，超时后重建连接。
            self.connect()
            return None
        try:
            result = self.socket.recv_json()
        except ValueError as error:
            print(f"[ERROR] 视觉回复无法解析：{error}")
            return None
        if (
            not isinstance(result, dict)
            or ("task" in result and result["task"] != payload["task"])
            or ("request_id" in result and result["request_id"] != payload["request_id"])
        ):
            print("[ERROR] 视觉回复与本次请求不匹配")
            return None
        return result

    def close(self):
        if self.socket is not None:
            self.socket.close()
            self.socket = None


def print_result(result):
    if result is None:
        return
    print(f"[RECV] {result}")
    if result.get("msg") != "ok":
        return
    if "action_status" in result and (
        result["action_status"] != 1002 or result.get("error_code") != 0
        or result.get("usable") is not True or result.get("observation_code") != 0
    ):
        print("[WARN] 视觉回复状态不一致")
        return

    xyz = result.get("xyz")
    if not isinstance(xyz, (tuple, list)) or len(xyz) != 3 or any(
        type(value) not in (int, float) or not math.isfinite(value) for value in xyz
    ):
        print("[WARN] msg=ok，但 xyz 格式错误")
        return
    x, y, z = xyz
    print(f"[RECV] 坐标：x={x:.6f} m，y={y:.6f} m，z={z:.6f} m")
    for field, label in (("radius", "平面有效半径"), ("nominal_radius_m", "活塞先验半径")):
        radius = result.get(field)
        if type(radius) in (int, float) and math.isfinite(radius) and radius > 0:
            print(f"[RECV] {label}：{radius:.6f} m")


def main():
    network = load_config()["network"]
    client = VisionTaskClient(
        f"tcp://{network['server_host']}:{network['port']}",
        timeout_ms=network["timeout_ms"],
    )
    print("[INFO] 输入 0 查工件，输入 1 查空位，输入 q 退出")
    try:
        while True:
            task = input("\n请输入任务编号 0 / 1：").strip()
            if task.lower() == "q":
                break
            if task not in ("0", "1"):
                print("[WARN] 只支持输入 0、1 或 q")
                continue
            print_result(client.request(task))
    except (KeyboardInterrupt, EOFError):
        print("\n[INFO] 用户中断")
    finally:
        client.close()
        print("[INFO] 测试端退出")


if __name__ == "__main__":
    main()
