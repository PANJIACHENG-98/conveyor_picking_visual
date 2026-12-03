# 机器人视觉接口的命令行联调客户端
# 从 config/system_config.json 读取服务器地址、端口和超时，通过 ZeroMQ REQ 发送请求并打印 JSON 回复。
# 执行 python main_robot.py 进入交互模式。输入 100 查状态、101 单次识别、108 启动、109 查询、110 停止。
# 旧协议分别用 0 查活塞、1 查空位。可用 --size-tolerance-pct 指定 V1 活塞半径的允许偏差百分比。
# V1 启动前核对相机、标定和输出坐标系，接收时校验请求编号、批次、帧序和图像年龄。
# 通信超时后重建 REQ 连接。本脚本用于观察结果和联调，报文输出到终端。

"""Interactive K2 protocol client. Sends observations only."""

import argparse
import json
import math
import time
from uuid import uuid4

import zmq

from utils import k2_protocol as k2
from utils.config import load_config


def valid_vector(value, size):
    return isinstance(value, list) and len(value) == size and all(k2.number(n) for n in value)


def validate_reply(req, result, elapsed_ms, max_age=None):
    def invalid():
        raise k2.K2Error(-1110, "V1 回复字段、批次或目标数据无效")

    if (not isinstance(result, dict) or set(result) != k2.FIELDS or type(result["protocol_version"]) is not int
        or result["protocol_version"] != 1 or result["request_id"] != req["request_id"]
        or type(result["task_code"]) is not int or result["task_code"] != req["task_code"]
        or type(result["action_status"]) is not int or type(result["error_code"]) is not int
        or not isinstance(result["data"], dict)
        or (result["message"] is not None and not isinstance(result["message"], str))):
        invalid()
    task, run, data = result["task_code"], result["task_run_id"], result["data"]
    if task in (109, 110) and run != req["task_run_id"]:
        invalid()
    if result["action_status"] == 1003:
        if not -1121 <= result["error_code"] <= -1101 or data or (task not in (109, 110) and run is not None):
            invalid()
        return
    if result["action_status"] != 1002 or result["error_code"] != 0:
        invalid()
    if task == 100:
        if (run is not None or type(data.get("service_ready")) is not bool or not k2.identifier(data.get("server_boot_id"))
            or not isinstance(data.get("tasks"), list) or any(type(t) is not int for t in data["tasks"])
            or not isinstance(data.get("profiles"), list)):
            invalid()
        return
    if not k2.identifier(run):
        invalid()
    if task in (108, 110):
        if data != {"run_status": 1001 if task == 108 else 1004} or type(data["run_status"]) is not int:
            invalid()
        return
    if set(data) != {"observation_code", "targets", "frame_seq", "frame_age_ms"}:
        invalid()
    code, targets, seq, age = (data[k] for k in ("observation_code", "targets", "frame_seq", "frame_age_ms"))
    if (type(code) is not int or code not in range(13) or not isinstance(targets, list)
        or bool(targets) != (code == 0)):
        invalid()
    if seq is None or age is None:
        if code != 11 or seq is not None or age is not None:
            invalid()
        return
    if type(seq) is not int or seq <= 0 or type(age) is not int or age < 0:
        invalid()
    after = req["data"].get("after_frame_seq")
    if after is not None and seq <= after and code != 11:
        invalid()
    if code == 0 and (max_age is None or age + elapsed_ms > max_age):
        raise k2.K2Error(-1112, "源图年龄加请求往返耗时已超过当前 profile 上限")
    ids = set()
    for target in targets:
        if (not isinstance(target, dict) or set(target) != {"target_id", "position_m", "orientation_xyzw", "radius_m"}
            or not k2.identifier(target["target_id"]) or target["target_id"] in ids
            or not valid_vector(target["position_m"], 3) or not k2.number(target["radius_m"]) or target["radius_m"] <= 0):
            invalid()
        orientation = target["orientation_xyzw"]
        if orientation is not None and (not valid_vector(orientation, 4) or
                not math.isclose(sum(x*x for x in orientation), 1, abs_tol=1e-5)):
            invalid()
        ids.add(target["target_id"])


class VisionTaskClient:
    def __init__(self, server_address, timeout_ms=None):
        self.server_address = server_address
        self.timeout_ms = load_config()["network"]["timeout_ms"] if timeout_ms is None else timeout_ms
        self.socket = None
        self.boot_id = self.run_id = self.last_seq = self.max_age = None
        self.connect()

    def connect(self):
        self.close()
        self.run_id = self.last_seq = self.max_age = None
        self.socket = zmq.Context.instance().socket(zmq.REQ)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.SNDTIMEO, min(3000, self.timeout_ms))
        self.socket.connect(self.server_address)

    def exchange(self, payload):
        started = time.monotonic()
        try:
            self.socket.send_json(payload, allow_nan=False)
            if not self.socket.poll(self.timeout_ms, zmq.POLLIN):
                raise zmq.Again()
            parts = self.socket.recv_multipart()
        except zmq.ZMQError as exc:
            self.connect()
            raise k2.K2Error(-1101 if isinstance(exc, zmq.Again) else -1102, "ZMQ 通信失败，已重建 REQ 连接") from exc
        try:
            result = k2.decode(parts)
        except (ValueError, RecursionError) as exc:
            raise k2.K2Error(-1110, f"视觉回复无效：{exc}") from exc
        return result, math.ceil((time.monotonic() - started) * 1000)

    def request(self, task):
        payload = {"task": str(task), "request_id": uuid4().hex}
        result, _ = self.exchange(payload)
        if (("task" in result and result["task"] != payload["task"]) or
            ("request_id" in result and result["request_id"] != payload["request_id"]) or "msg" not in result):
            raise k2.K2Error(-1110, "旧协议回复与请求不匹配")
        return result

    def v1(self, task, data=None, run=None):
        payload = k2.request(task, data, run)
        result, elapsed = self.exchange(payload)
        validate_reply(payload, result, elapsed, self.max_age)
        if result["error_code"]:
            if result["error_code"] == -1113 and task in (109, 110):
                self.run_id = self.last_seq = None
            return result
        if task == 100:
            boot = result["data"]["server_boot_id"]
            if self.boot_id != boot:
                self.run_id = self.last_seq = self.max_age = None
            self.boot_id = boot
        elif task == 108:
            self.run_id, self.last_seq = result["task_run_id"], None
        elif task == 109 and result["data"]["frame_seq"] is not None:
            seq = result["data"]["frame_seq"]
            if self.last_seq is not None and seq < self.last_seq:
                raise k2.K2Error(-1110, "检测源帧编号回退")
            self.last_seq = seq
        elif task == 110:
            self.run_id = self.last_seq = None
        return result

    def close(self):
        if self.socket is not None:
            self.socket.close()
            self.socket = None


def command(client, config, args, cmd):
    if cmd in ("0", "1"):
        return client.request(cmd)
    if cmd == "100" or cmd == "status":
        return client.v1(100)
    if cmd in ("101", "108"):
        status = client.v1(100)
        if status["error_code"]:
            return status
        info = status["data"]
        if not {101, int(cmd)} <= set(info["tasks"]):
            raise k2.K2Error(-1105, "服务未公布所请求的检测能力")
        # The revision is advertised at 100. An operator can pin an approved revision.
        local = k2.profile_summary(config, None)
        profile = next((p for p in info["profiles"] if isinstance(p, dict) and
                        p.get("profile_id") == local["profile_id"]), None)
        if not profile or not k2.identifier(profile.get("profile_revision")):
            raise k2.K2Error(-1113, "未找到本地登记的视觉 profile")
        if profile.get("frame_id") != "head_end" or profile.get("unit") != "m":
            raise k2.K2Error(-1111, "视觉输出坐标系或单位不符")
        if not local["calibration_id"] or any(profile.get(k) != local[k] for k in ("calibration_id", "camera_id")):
            raise k2.K2Error(-1116, "本机登记的相机或标定与服务不一致")
        if args.profile_revision and args.profile_revision != profile["profile_revision"]:
            raise k2.K2Error(-1113, "服务器配置与指定版本不符")
        if type(profile.get("max_frame_age_ms")) is not int or profile["max_frame_age_ms"] <= 0:
            raise k2.K2Error(-1110, "profile 缺少有效的源图年龄上限")
        client.max_age = profile["max_frame_age_ms"]
        pct = args.size_tolerance_pct if args.size_tolerance_pct is not None else config["piston"]["radius_tolerance_percent"]
        if not k2.number(pct) or pct < 0:
            raise k2.K2Error(-1104, "请用 --size-tolerance-pct 指定非负的有限数值")
        params = {"profile_id": profile["profile_id"], "profile_revision": profile["profile_revision"],
                  "pose_revision": args.pose_revision or "manual-" + uuid4().hex, "size_tolerance_pct": pct}
        if cmd == "108":
            params["detector_task_code"] = 101
        else:
            params["save_point_cloud"] = args.save_point_cloud is not False
        return client.v1(int(cmd), params)
    if cmd in ("109", "110"):
        if not client.run_id:
            raise k2.K2Error(-1113, "本客户端尚未登记连续批次")
        return client.v1(int(cmd), {"after_frame_seq": client.last_seq} if cmd == "109" else {}, client.run_id)
    raise k2.K2Error(-1105, "命令无效")


def print_point_cloud_export(client, result):
    if result["error_code"]:
        return
    if not result["data"]["targets"]:
        print("[POINT CLOUD] 本次没有选中活塞")
        return
    response = client.v1(100, {"debug_query": {"request_id": result["request_id"]}})
    debug = response["data"].get("debug") or {}
    if debug.get("point_cloud_dir"):
        print(f'[POINT CLOUD] {debug["point_cloud_dir"]}')
    else:
        reason = debug.get("point_cloud_error") or response["message"] or "未找到点云导出记录"
        print(f"[POINT CLOUD] {reason}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?", choices=("status", "100", "101", "0", "1"))
    parser.add_argument("--pose-revision")
    parser.add_argument("--profile-revision")
    parser.add_argument("--size-tolerance-pct", type=float)
    cloud = parser.add_mutually_exclusive_group()
    cloud.add_argument("--save-point-cloud", action="store_true", default=None,
                       help="保存任务 101 首选活塞的点云（默认）")
    cloud.add_argument("--no-save-point-cloud", dest="save_point_cloud", action="store_false",
                       help="关闭任务 101 的点云保存")
    args = parser.parse_args()
    if args.save_point_cloud is not None and args.task not in (None, "101"):
        parser.error("点云保存选项仅用于任务 101")
    config = load_config()
    network = config["network"]
    client = VisionTaskClient(f"tcp://{network['server_host']}:{network['port']}", network["timeout_ms"])
    try:
        if not args.task:
            print("100 状态 | 101 单次活塞 | 108 启动 | 109 查询新帧 | 110 停止 | 0/1 旧任务 | q 退出")
        while True:
            cmd = args.task or input("> ").strip()
            if cmd.lower() == "q":
                break
            try:
                result = command(client, config, args, cmd)
                print(json.dumps(result, ensure_ascii=False))
                if cmd == "101" and args.save_point_cloud is not False:
                    print_point_cloud_export(client, result)
            except k2.K2Error as exc:
                print(f"[ERROR] {exc.code} {exc}")
            if args.task:
                break
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        try:
            if client.run_id:
                try:
                    print(json.dumps(client.v1(110, {}, client.run_id), ensure_ascii=False))
                except k2.K2Error as exc:
                    print(f"[ERROR] {exc.code} {exc}")
        finally:
            client.close()


if __name__ == "__main__":
    main()
