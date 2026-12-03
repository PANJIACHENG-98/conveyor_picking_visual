# K2 V1 与旧协议的离线回归测试
# 用合成 RGB-D 图、AprilTag 和模拟相机输入覆盖检测流程，并通过进程内 ZeroMQ 验证收发。
# 主要检查报文校验、候选中心与半径、外参转换、多帧稳定性，以及超时、过期帧和停止后的结果处理。
# 从项目根目录运行 python -m unittest discover -s tests -v，可在无物理相机的环境执行。

"""Offline K2 acceptance tests with synthetic RGB-D and real in-process ZeroMQ."""

from argparse import Namespace
import copy
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
import time
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

import cv2
import numpy as np
import zmq

from main_camera import Detectors, wire_reply
from main_robot import VisionTaskClient, command, validate_reply
from tasks.item_detect import project_piston_rim
from tasks.piston_tracking import PistonTracker
from tools.view_point_cloud import load_cloud
from utils import config as config_files
from utils import k2_protocol as k2
from utils.camera import Capture, RGBDCamera, RGBDFrame, _RealSense
from utils.config import load_config
from utils.mjpeg import MjpegPreview, annotate_preview
from utils.transform_utils import load_hand_eye_transform_mm
from utils.vision_service import Processed, VisionService


def disk_scene(centers=((95, 90), (230, 105)), radius=40):
    color = np.zeros((220, 340, 3), np.uint8)
    depth = np.zeros(color.shape[:2], np.uint16)
    boxes = []
    for x, y in centers:
        cv2.circle(depth, (x, y), radius, 500, -1)
        boxes.append({"bbox_xyxy": np.array([x-radius-2, y-radius-2, x+radius+2, y+radius+2]),
                      "class_id": 0, "confidence": 0.99})
    matrix = np.array([[500., 0., 170.], [0., 500., 110.], [0., 0., 1.]])
    return RGBDFrame(color, depth, matrix, np.zeros(5), 0.001), boxes


class ConfigTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        directory = Path(temp.name)
        self.system = directory / "system_config.json"
        self.tuning = directory / "tuning_config.json"
        self.legacy = directory / "config.json"
        self.merged = load_config()
        paths = patch.multiple(config_files, SYSTEM_CONFIG_PATH=self.system,
                               TUNING_CONFIG_PATH=self.tuning, LEGACY_CONFIG_PATH=self.legacy)
        paths.start()
        self.addCleanup(paths.stop)

    def test_split_loads_tuning_and_rejects_duplicate_settings(self):
        fitting = self.merged["piston"].pop("fitting")
        fitting["min_depth_coverage"] = 0.42
        self.system.write_text(json.dumps(self.merged), encoding="utf-8")
        self.tuning.write_text(json.dumps({"piston": {"fitting": fitting}}), encoding="utf-8")
        self.assertEqual(load_config()["piston"]["fitting"]["min_depth_coverage"], 0.42)
        self.merged["piston"]["fitting"] = fitting
        self.system.write_text(json.dumps(self.merged), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "重复设置 piston"):
            load_config()

    def test_legacy_config_normalizes_old_fitting_paths(self):
        self.merged["piston"].pop("fitting")
        self.merged["piston"].update(min_depth_coverage=0.4, min_plane_inlier_ratio=0.6)
        self.merged["vision_v1"]["max_circle_residual_ratio"] = 0.12
        self.legacy.write_text(json.dumps(self.merged), encoding="utf-8")
        loaded = load_config()
        fitting = loaded["piston"]["fitting"]
        self.assertEqual((fitting["min_depth_coverage"], fitting["min_plane_inlier_ratio"],
                          fitting["max_circle_residual_ratio"]), (0.4, 0.6, 0.12))


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()
        self.cfg["piston"].update(nominal_radius_mm=40, radius_tolerance_percent=12.5, stationarity=None)
        self.cfg["piston"]["fitting"].update(min_plane_inlier_ratio=0.5, max_circle_residual_ratio=0.07)
        self.cfg["vision_v1"].update(detection_hz=100, max_frame_age_ms=1500)
        self.cfg["vision_v1"]["stability"].update(min_span_ms=25)
        self.profile = k2.profile_summary(self.cfg, "fixture")
        transform = load_hand_eye_transform_mm(self.cfg["camera"])
        model = type("Model", (), {"names": {0: "piston"}})()
        self.alg = Detectors(self.cfg, model, transform)
        self.service = VisionService(self.cfg, self.profile, self.alg)
        self.addCleanup(self.service.close)
        self.frame, self.boxes = disk_scene()
        patched = patch("tasks.item_detect.detect_objects", side_effect=lambda **kwargs: self.boxes)
        patched.start()
        self.addCleanup(patched.stop)
        self.n = 0
        self.publish()

    def publish(self):
        self.n += 1
        now = time.monotonic()
        self.service.captured(Capture(self.frame, now, now, (self.n, self.n), (now, now)))

    def test_frame_sequence_follows_source_timestamps_through_counter_rollback(self):
        previous = self.service.capture
        now = previous.captured_at + 0.03
        fresh = Capture(self.frame, now, now, (0, 0), (now, now))
        self.service.captured(fresh)
        self.assertEqual(self.service.seq, 2)
        self.assertIs(self.service.capture, fresh)
        now += 0.03
        repeated_depth = Capture(self.frame, now, now, (1, 1), (now, fresh.source_times[1]))
        self.service.captured(repeated_depth)
        self.assertEqual(self.service.seq, 2)
        self.assertIs(self.service.capture, fresh)

    def start_req(self, task=108, **overrides):
        params = {"profile_id": self.profile["profile_id"], "profile_revision": self.profile["profile_revision"],
                  "pose_revision": "bench-1", "size_tolerance_pct": 5}
        if task == 108:
            params["detector_task_code"] = 101
        params.update(overrides)
        return k2.request(task, params)

    def activate(self, **options):
        r = self.service.handle(self.start_req(**options))
        self.assertEqual(r["error_code"], 0, r)
        return r["task_run_id"]

    def query(self, run, after=None):
        return self.service.handle(k2.request(109, {"after_frame_seq": after}, run))

    def next_result(self, run):
        self.publish()
        with self.service.changed:
            self.assertTrue(self.service.changed.wait_for(lambda: self.service.active.fault or (
                self.service.active.latest and self.service.active.latest[0] == self.n), timeout=3))
        return self.query(run)

    def test_wire_validation_and_legacy_separation(self):
        for key in k2.FIELDS:
            bad = self.start_req()
            del bad[key]
            r = wire_reply(self.service, [json.dumps(bad).encode()])
            self.assertEqual((set(r), r["error_code"], r["data"]), (k2.FIELDS, -1104, {}), key)
        for value in (True, "1", None):
            bad = dict(self.start_req(), protocol_version=value)
            self.assertEqual(self.service.handle(bad)["error_code"], -1104)
        self.assertEqual(self.service.handle(dict(self.start_req(), protocol_version=2))["error_code"], -1103)
        for parts in ([b'{"task":"0","task_code":101}'], [b'x' * (1_048_576 + 1)],
                      [b'{}', b'{}'], [b'{"bad":1e999}'], [b'{"a":1,"a":2}'], [b'{"a":NaN}']):
            self.assertEqual(wire_reply(self.service, parts)["error_code"], -1104)
        for pct in (None, True, "5", -1):
            self.assertEqual(self.service.handle(self.start_req(size_tolerance_pct=pct))["error_code"], -1104)
        for options in ({"profile_revision": "old"}, {"pose_revision": ""}, {"observation_mode": "chassis_servo"}):
            self.assertLess(self.service.handle(self.start_req(**options))["error_code"], 0)
        status = self.service.handle(k2.request(100))["data"]
        self.assertEqual(status["tasks"], [100, 101, 108, 109, 110])
        self.assertEqual(status["profiles"][0]["frame_id"], "head_end")
        self.assertEqual(self.service.handle(k2.request(104, {"tray_id": "unknown"}))["error_code"], -1105)
        self.assertEqual(self.service.handle(self.start_req(detector_task_code=104))["error_code"], -1105)
        self.service.camera_failed(k2.K2Error(-1106, "offline"))
        for t in (0, 1):
            self.assertEqual(wire_reply(self.service, [json.dumps({"task": t}).encode()]),
                             {"task": str(t), "msg": "camera_unavailable", "xyz": None, "radius": None})

    def test_stable_candidates_age_and_diagnostics(self):
        run = self.activate()
        cold = self.query(run)["data"]
        self.assertEqual(cold, {"observation_code": 11, "frame_seq": None, "frame_age_ms": None, "targets": []})
        for _ in range(3):
            r = self.next_result(run)
            time.sleep(.016)
        self.assertEqual(r["data"]["observation_code"], 0, r)
        targets = r["data"]["targets"]
        self.assertEqual(len({t["target_id"] for t in targets}), 2)
        for target in targets:
            self.assertAlmostEqual(target["radius_m"], .040, delta=.001)
            self.assertIsNone(target["orientation_xyzw"])
        # Position is transformed by the configured hand-eye exactly once.
        matrix = np.array(self.cfg["camera"]["profiles"]["realsense"]["T_head_camera"])
        expected = [(matrix @ [(x-170)*.001, (y-110)*.001, .5, 1])[:3] for x, y in ((95,90), (230,105))]
        for xyz in expected:
            self.assertTrue(any(np.allclose(t["position_m"], xyz, atol=.001) for t in targets))
        seq = r["data"]["frame_seq"]
        repeated = self.query(run, seq)["data"]
        self.assertEqual((repeated["observation_code"], repeated["frame_seq"], repeated["targets"]), (11, seq, []))
        self.assertGreater(repeated["frame_age_ms"], r["data"]["frame_age_ms"])
        self.service.captured(self.service.capture)
        self.assertEqual(self.service.seq, seq)
        for selector in ({"request_id": r["request_id"]}, {"task_run_id": run, "frame_seq": seq}):
            debug = self.service.handle(k2.request(100, {"debug_query": selector}))["data"]["debug"]
            self.assertEqual(debug["frame_seq"], seq)
            self.assertIn("measured_radius_m", debug["size_checks"][0])
        self.assertEqual(self.service.handle(k2.request(100, {"debug_query": {"request_id": "absent"}}))["data"]["debug"], None)
        self.profile["max_frame_age_ms"] = 1
        self.assertEqual((self.query(run)["error_code"], self.query(run)["data"]), (-1112, {}))

    def test_v1_selects_nearest_usable_piston_to_image_bottom_center(self):
        self.frame, self.boxes = disk_scene(((62, 147), (176, 115)))
        # This box is closer than both valid pistons but has no supporting depth.
        self.boxes.insert(0, {"bbox_xyxy": np.array([156, 195, 184, 217]),
                              "class_id": 0, "confidence": 0.99})
        run = self.activate()
        for _ in range(3):
            result = self.next_result(run)
            time.sleep(.016)

        targets = result["data"]["targets"]
        self.assertEqual(result["data"]["observation_code"], 0)
        self.assertEqual(len(targets), 2)
        matrix = np.array(self.cfg["camera"]["profiles"]["realsense"]["T_head_camera"])
        # The more central piston wins even though the left piston is lower in the frame.
        expected_positions = [(matrix @ [(x - 170) * .001, (y - 110) * .001, .5, 1])[:3]
                              for x, y in ((176, 115), (62, 147))]
        np.testing.assert_allclose([target["position_m"] for target in targets], expected_positions, atol=.001)
        debug = self.service.handle(k2.request(100, {"debug_query": {"request_id": result["request_id"]}}))
        self.assertEqual(debug["data"]["debug"]["preferred_target_id"], targets[0]["target_id"])
        _, preview = self.service.preview()
        self.assertEqual(tuple(preview[115 - 42, 176 - 42]), (0, 0, 255))

    def test_continuous_preview_waits_before_replacing_selected_piston(self):
        self.frame, self.boxes = disk_scene(((110, 120), (230, 120)))
        run = self.activate()
        for _ in range(3):
            result = self.next_result(run)
            time.sleep(.016)
        first, second = [target["target_id"] for target in result["data"]["targets"]]

        def selected(result):
            query = {"task_run_id": run, "frame_seq": result["data"]["frame_seq"]}
            debug = self.service.handle(k2.request(100, {"debug_query": query}))
            return debug["data"]["debug"]["preview_selected_target_id"]

        self.assertEqual(selected(result), first)
        self.boxes[1]["bbox_xyxy"] -= [1, 0, 1, 0]
        result = self.next_result(run)
        self.assertEqual(result["data"]["targets"][0]["target_id"], second)
        self.assertEqual(selected(result), first)

        self.boxes.pop(0)
        for _ in range(2):
            self.assertIsNone(selected(self.next_result(run)))
        self.assertEqual(selected(self.next_result(run)), second)

    def test_size_quality_motion_and_no_target(self):
        run = self.activate(size_tolerance_pct=0)
        self.assertEqual(self.next_result(run)["data"]["observation_code"], 12)
        self.service.handle(k2.request(110, {}, run))
        run = self.activate()
        self.next_result(run)
        self.frame, self.boxes = disk_scene(((105, 90), (240, 105)))
        moving = self.next_result(run)["data"]
        self.assertEqual((moving["observation_code"], moving["targets"]), (2, []))
        self.frame, self.boxes = disk_scene(())
        self.assertEqual(self.next_result(run)["data"]["observation_code"], 1)
        self.frame, self.boxes = disk_scene()
        self.frame.depth.fill(0)
        self.assertEqual(self.next_result(run)["data"]["observation_code"], 3)
        self.cfg["vision_v1"]["require_conveyor_feedback"] = True
        self.assertEqual(self.next_result(run)["data"]["observation_code"], 6)

    def test_tolerance_includes_the_boundary(self):
        run = self.activate()
        with patch("tasks.item_detect.fit_piston_rim", return_value=(np.array([0., 0., .5]), .042, .0)):
            result = self.next_result(run)
        self.assertEqual(result["data"]["observation_code"], 11)
        details = self.service.handle(k2.request(100, {"debug_query": {"request_id": result["request_id"]}}))
        self.assertTrue(all(check["reason"] == "ok" for check in details["data"]["debug"]["size_checks"]))

    def test_tuned_depth_range_rejects_points_and_changes_profile_revision(self):
        self.cfg["piston"]["fitting"].update(min_depth_m=0.51, max_depth_m=1.0)
        revision = k2.profile_summary(self.cfg, "fixture")["profile_revision"]
        self.assertNotEqual(revision, self.profile["profile_revision"])
        run = self.activate()
        result = self.next_result(run)
        self.assertEqual((result["data"]["observation_code"], result["data"]["targets"]), (3, []))
        diagnostic = self.service.handle(k2.request(100, {"debug_query": {"request_id": result["request_id"]}}))
        checks = diagnostic["data"]["debug"]["size_checks"]
        self.assertEqual([check["reason"] for check in checks], ["missing_depth", "missing_depth"])

    def test_rim_rejection_records_residual_after_plane_passes(self):
        self.frame, self.boxes = disk_scene(())
        cv2.ellipse(self.frame.depth, (170, 110), (40, 25), 0, 0, 360, 500, -1)
        self.boxes.append({"bbox_xyxy": np.array([128, 83, 212, 137]),
                           "class_id": 0, "confidence": 0.99})
        run = self.activate()
        result = self.next_result(run)
        self.assertEqual(result["data"]["observation_code"], 3)
        self.assertEqual(result["data"]["targets"], [])
        self.assertIn("圆轮廓偏差过大", result["message"])
        diagnostic = self.service.handle(k2.request(100, {"debug_query": {"request_id": result["request_id"]}}))
        check, = diagnostic["data"]["debug"]["size_checks"]
        self.assertEqual(check["reason"], "circle_residual_high")
        self.assertGreaterEqual(check["plane_inlier_ratio"], check["min_plane_inlier_ratio"])
        self.assertGreater(check["circle_residual_ratio"], check["max_circle_residual_ratio"])
        self.assertIn(f'{check["circle_residual_ratio"]:.1%}', result["message"])
        _, preview = self.service.preview()
        blue, green, red = cv2.split(preview)
        self.assertTrue(np.any((blue == 0) & (green > 100) & (green < 170) & (red > 170)))

    def test_v1_preview_draws_fitted_center_and_bbox_center_separately(self):
        self.frame, self.boxes = disk_scene(((110, 110),))
        # Offset the YOLO box center while keeping the whole measured disc inside it.
        self.boxes[0]["bbox_xyxy"] = np.array([67, 67, 175, 153])
        run = self.activate()
        self.assertEqual(self.next_result(run)["data"]["observation_code"], 11)
        _, preview = self.service.preview()
        self.assertEqual(tuple(preview[110, 110]), (0, 0, 255))
        box_center = preview[110, 121]
        self.assertTrue(np.all(box_center > 150) and np.ptp(box_center) == 0)
        self.assertTrue(np.any(np.all(preview[107:114, 148:153] == (255, 255, 0), axis=2)))

    def test_single_observation_holds_annotated_rejection_frame(self):
        replies = []
        request = self.start_req(101)

        def low_plane_ratio(pcd, *args, **kwargs):
            return {"inlier_count": int(len(pcd.points) * .44)}

        with patch("tasks.item_detect.fit_plane_and_normal", side_effect=low_plane_ratio):
            observing = Thread(target=lambda: replies.append(self.service.handle(request)), daemon=True)
            observing.start()
            with self.service.changed:
                self.assertTrue(self.service.changed.wait_for(lambda: self.service.active is not None, timeout=2))
            self.publish()
            observing.join(timeout=2)

        result, = replies
        self.assertEqual(result["error_code"], 0)
        self.assertEqual(result["data"]["observation_code"], 3)
        self.assertEqual(result["data"]["targets"], [])
        self.assertIn("最高 44.0%", result["message"])
        self.assertIn("至少 50%", result["message"])
        key, image = self.service.preview()
        self.assertEqual(key, (result["task_run_id"], result["data"]["frame_seq"], 3, True))
        self.assertTrue(np.any(image[:, :, 1] > self.frame.color[:, :, 1]))
        self.assertIsNone(self.service.single_preview[0])
        self.publish()
        self.assertEqual(self.service.preview()[0], key)
        run = self.activate()
        self.assertEqual(self.service.preview()[0], (run, self.n, None, False))

    def test_retries_busy_stop_and_camera_fault(self):
        req = self.start_req()
        opened = self.service.handle(req)
        run = opened["task_run_id"]
        retry = copy.deepcopy(req)
        retry["data"]["size_tolerance_pct"] = 5.0
        self.assertEqual(self.service.handle(retry), opened)
        self.assertEqual(self.service.handle(dict(req, data={}))["error_code"], -1115)
        self.assertEqual(self.service.handle(self.start_req(101))["error_code"], -1114)
        self.assertEqual(wire_reply(self.service, [b'{"task":"1"}'])["msg"], "service_busy")
        self.service.camera_failed(k2.K2Error(-1107, "injected SDK failure"))
        failed = self.query(run)
        self.assertEqual((failed["error_code"], failed["task_run_id"], failed["data"]), (-1107, run, {}))
        stop = k2.request(110, {}, run)
        self.assertEqual(self.service.handle(stop)["data"], {"run_status": 1004})
        self.assertEqual(self.service.handle(stop)["data"], {"run_status": 1004})
        self.assertEqual(self.query(run)["error_code"], -1113)
        self.assertEqual(self.service.handle(req)["error_code"], -1113)
        self.publish()
        self.assertNotEqual(self.activate(), run)

    def test_late_detection_cannot_publish_after_stop(self):
        started, release = Event(), Event()
        def delayed(run, capture):
            started.set()
            release.wait(2)
            return Processed({"observation_code": 1, "targets": []})
        self.service.process = delayed
        run = self.activate()
        self.publish()
        self.assertTrue(started.wait(2))
        self.service.handle(k2.request(110, {}, run))
        current = self.activate()
        release.set()
        self.assertIsNone(self.query(current)["data"]["frame_seq"])
        self.assertEqual(self.next_result(current)["data"]["observation_code"], 1)
        self.assertEqual(self.query(run)["error_code"], -1113)

    def test_budget_and_missing_calibration(self):
        self.profile["calibration_id"] = None
        self.assertEqual(self.service.handle(self.start_req())["error_code"], -1116)
        self.profile["calibration_id"] = "bench"
        self.cfg["piston"]["nominal_radius_mm"] = None
        self.assertEqual(self.service.handle(self.start_req())["error_code"], -1104)
        self.cfg["piston"]["nominal_radius_mm"] = 40
        self.profile["processing_timeout_ms"] = 20
        r = self.service.handle(self.start_req(101))
        self.assertEqual((r["error_code"], r["task_run_id"], r["data"]), (-1109, None, {}))

    def test_real_req_rep_single_and_legacy_slot(self):
        endpoint = "inproc://vision-" + uuid4().hex
        bound, stopped = Event(), Event()
        def server():
            sock = zmq.Context.instance().socket(zmq.REP)
            sock.bind(endpoint)
            bound.set()
            try:
                while not stopped.is_set():
                    if sock.poll(20):
                        sock.send_json(wire_reply(self.service, sock.recv_multipart()), allow_nan=False)
            finally:
                sock.close(0)
        def frames():
            while not stopped.wait(.02):
                self.publish()
        threads = [Thread(target=server), Thread(target=frames)]
        for t in threads:
            t.start()
        self.assertTrue(bound.wait(2))
        client = VisionTaskClient(endpoint, 4000)
        try:
            self.assertTrue(client.v1(100)["data"]["service_ready"])
            client.max_age = self.profile["max_frame_age_ms"]
            with TemporaryDirectory() as tmp:
                cloud_dir = Path(tmp) / "clouds"
                with patch("utils.point_cloud_debug.POINT_CLOUD_DIR", cloud_dir), \
                     patch("tools.view_point_cloud.POINT_CLOUD_DIR", cloud_dir):
                    args = Namespace(pose_revision="bench-1", profile_revision=None, size_tolerance_pct=5,
                                     save_point_cloud=False)
                    r = command(client, self.cfg, args, "101")
                    self.assertEqual(len(r["data"]["targets"]), 2, r)
                    self.assertFalse(cloud_dir.exists())
                    self.assertEqual(client.v1(101, self.start_req(101, save_point_cloud="true")["data"])["error_code"], -1104)
                    self.assertEqual(client.v1(108, self.start_req(save_point_cloud=True)["data"])["error_code"], -1104)

                    # Put depth outliers inside the preferred box but outside the piston.
                    self.frame.depth[65:68, 191:194] = 560
                    r = client.v1(101, self.start_req(101)["data"])
                    self.assertEqual(len(r["data"]["targets"]), 2, r)
                    response = client.v1(100, {"debug_query": {"request_id": r["request_id"]}})
                    directory = Path(response["data"]["debug"]["point_cloud_dir"])
                    self.assertEqual(list(cloud_dir.iterdir()), [directory])
                    _, raw, metadata = load_cloud(None, "input")
                    _, inliers, _ = load_cloud(directory, "inliers")
                    self.assertEqual(metadata["target_id"], r["data"]["targets"][0]["target_id"])
                    self.assertEqual(metadata["frame_seq"], r["data"]["frame_seq"])
                    key, image = self.service.preview()
                    self.assertEqual(key, (metadata["task_run_id"], metadata["frame_seq"], 0, True))
                    left, top, _, _ = map(int, metadata["bbox_xyxy"])
                    self.assertEqual(tuple(image[top, left]), (0, 0, 255))
                    self.assertEqual(metadata["input_points"], len(raw.points))
                    self.assertEqual(metadata["inlier_points"], len(inliers.points))
                    self.assertGreater(len(raw.points), len(inliers.points))
                    self.assertTrue(raw.has_colors())
                    self.assertAlmostEqual(inliers.get_center()[0], .06, delta=.001)
                    np.testing.assert_allclose(np.asarray(inliers.points)[:, 2], .5, atol=1e-6)

                    args.save_point_cloud = None
                    r = command(client, self.cfg, args, "101")
                    self.assertEqual(r["data"]["observation_code"], 0)
                    saved = set(cloud_dir.iterdir())
                    self.assertEqual(len(saved), 2)

                    self.frame, self.boxes = disk_scene(())
                    r = command(client, self.cfg, args, "101")
                    self.assertEqual(r["data"]["observation_code"], 1)
                    self.assertEqual(set(cloud_dir.iterdir()), saved)
                    self.frame, self.boxes = disk_scene()

            with TemporaryDirectory() as tmp, patch("tasks.item_detect.RESULT_IMAGE_PATH", Path(tmp)/"item.png"), \
                 patch("tasks.tag_detect.RESULT_PATH", Path(tmp)/"tag.png"), patch("tasks.tag_detect.detect_objects_in_roi", return_value=[]):
                self.assertEqual(client.request("0")["msg"], "ok")
                image = np.full((480, 640, 3), 255, np.uint8)
                tags = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_16h5)
                for i, (x, y) in enumerate(((190, 185), (410, 185), (190, 255), (410, 255))):
                    marker = cv2.aruco.generateImageMarker(tags, i, 36)
                    image[y:y+36, x:x+36] = marker[:, :, None]
                self.frame = RGBDFrame(image, np.full((480, 640), 700, np.uint16), self.frame.camera_matrix, np.zeros(5), .001)
                slot = client.request("1")
                self.assertEqual((slot["msg"], slot["slot_id"], slot["radius"]), ("ok", 2, None))
                self.assertTrue((Path(tmp)/"tag.png").is_file())
        finally:
            client.close()
            stopped.set()
            for t in threads:
                t.join(2)

    def test_client_rejects_expired_and_mismatched_points(self):
        req = k2.request(109, {"after_frame_seq": 1}, "run")
        good = {"target_id":"a", "position_m":[0,0,1], "orientation_xyzw":None, "radius_m":.04}
        result = k2.reply(req, {"frame_seq":2, "frame_age_ms":30, "observation_code":0, "targets":[good]})
        validate_reply(req, result, 10, 100)
        with self.assertRaises(k2.K2Error) as exc:
            validate_reply(req, result, 75, 100)
        self.assertEqual(exc.exception.code, -1112)
        for wrong in (dict(result, task_run_id="other"), dict(result, action_status=1001),
                      dict(result, data=dict(result["data"], frame_seq=1)), dict(result, data=dict(result["data"], targets=[]))):
            with self.assertRaises(k2.K2Error):
                validate_reply(req, wrong, 1, 100)


class TrackingTests(unittest.TestCase):
    def test_association_loss_gap_and_motion_restart(self):
        track = PistonTracker(load_config()["vision_v1"]["stability"])
        def item(x):
            return {"candidate": {"bbox_xyxy":[x,20,x+50,70],"class_id":0}, "xyz":[.001*x,0.,.5]}
        def observe(items, t):
            return track.update(items, t, t)
        a = item(20)
        for t in (1.,1.1,1.21):
            keep, code, _ = observe([a], t)
        self.assertEqual((code, keep[0][0]), (0,"piston-1"))
        self.assertEqual(observe([a], 1.9)[1], 11)
        self.assertEqual(observe([a, item(22)], 2.)[1], 5)
        self.assertEqual(observe([a], 2.1)[1], 11)


class CaptureTests(unittest.TestCase):
    def fake_camera(self):
        config = load_config()["camera"]
        config["active"] = "realsense"
        profile = config["profiles"]["realsense"]
        width, height, _ = profile["color"]
        color = np.zeros((height, width, 3), np.uint8)
        depth = np.zeros((height, width), np.uint16)
        with patch("utils.camera._RealSense") as make_backend:
            camera = RGBDCamera(config)
        camera.backend.discard_pending.return_value = True
        return camera, color, depth

    def test_capture_survives_counter_rollback_and_ignores_repeated_or_old_frames(self):
        camera, color, depth = self.fake_camera()
        metadata = iter((
            ((101, 99), (10.000, 9.995)),
            ((102, 100), (10.033, 9.995)),  # A reused depth image with a different frame number.
            ((103, 98), (10.066, 9.962)),   # Out-of-order depth image.
            ((104, 101), (10.000, 10.028)), # A reused color image.
            ((2, 1), (10.099, 10.094)),     # Both time stamps advanced despite the counters resetting.
            ((3, 2), (10.132, 10.127)),
        ))

        def read(*args):
            ids, stamps = next(metadata)
            return color, depth, 0.001, time.monotonic(), ids, stamps

        camera.backend.read.side_effect = read
        with camera:
            self.assertEqual(camera.read_capture(100, fresh=True).source_ids, (101, 99))
            self.assertIsNone(camera.read_capture(100))
            with self.assertLogs("vision", "WARNING") as warnings:
                result = camera.read_capture(100, fresh=True)
            self.assertIn("帧计数回退", warnings.output[0])
            self.assertEqual(result.source_ids, (2, 1))
            self.assertEqual(result.source_times, (10.099, 10.094))
            self.assertLess(result.captured_at, result.received_at)
            self.assertEqual(camera.read_capture(100, fresh=True).source_ids, (3, 2))

    def test_persistent_duplicate_frames_cannot_satisfy_fresh_read(self):
        camera, color, depth = self.fake_camera()
        camera.backend.read.return_value = (
            color, depth, 0.001, time.monotonic(), (101, 99), (10.000, 9.995)
        )
        with camera:
            self.assertIsNotNone(camera.read_capture(100, fresh=True))
            self.assertIsNone(camera.read_capture(10, fresh=True))
        camera.backend.read.return_value = (
            color, depth, 0.001, time.monotonic(), (1, 1), (1.000, 0.995)
        )
        with camera:
            self.assertEqual(camera.read_capture(100, fresh=True).source_ids, (1, 1))

    def test_realsense_uses_a_consistent_sdk_arrival_clock(self):
        backend = _RealSense.__new__(_RealSense)
        backend.rs = Mock()
        frame = Mock()
        frame.supports_frame_metadata.return_value = True
        frame.get_frame_metadata.return_value = 1796124538693
        self.assertAlmostEqual(backend.frame_arrival_time(frame), 1796124538.693)
        frame.get_timestamp.assert_not_called()
        frame.get_frame_metadata.assert_called_once_with(backend.rs.frame_metadata_value.time_of_arrival)

        frame.supports_frame_metadata.return_value = False
        frame.get_frame_timestamp_domain.return_value = backend.rs.timestamp_domain.system_time
        frame.get_timestamp.return_value = 1796124538726
        self.assertAlmostEqual(backend.frame_arrival_time(frame), 1796124538.726)
        frame.get_frame_timestamp_domain.return_value = backend.rs.timestamp_domain.hardware_clock
        self.assertTrue(np.isnan(backend.frame_arrival_time(frame)))


class PreviewTests(unittest.TestCase):
    def test_tilted_circle_projects_to_a_foreshortened_outline(self):
        camera_k = np.array([[500., 0., 170.], [0., 500., 110.], [0., 0., 1.]])
        normal = np.array([0., np.sin(np.pi / 3), -np.cos(np.pi / 3)])
        center, outline = project_piston_rim(np.array([0., 0., .5]), .04, normal, camera_k, np.zeros(5))
        self.assertEqual(center, (170, 110))
        width, height = np.ptp(outline, axis=0)
        self.assertAlmostEqual(width, 80, delta=2)
        self.assertAlmostEqual(height, 40, delta=2)

    def test_encoder_overlays_measured_preview_rate(self):
        source = np.zeros((220, 640, 3), dtype=np.uint8)
        seq = 0

        def snapshot():
            nonlocal seq
            seq += 1
            return ("bench", seq, 3, False), source

        with patch("utils.mjpeg.ThreadingHTTPServer"), patch("utils.mjpeg.annotate_preview", wraps=annotate_preview) as annotator:
            preview = MjpegPreview("127.0.0.1", 0, 20, snapshot)
            try:
                with preview.changed:
                    self.assertTrue(preview.changed.wait_for(
                        lambda: preview.packet is not None and b"X-Frame-Seq: 4\r\n" in preview.packet,
                        timeout=2,
                    ))
                    jpeg = preview.packet.split(b"\r\n\r\n", 1)[1][:-2]
                rendered = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
                self.assertGreater(rendered[:45, :, :].max(), 100)
                self.assertFalse(source.any())
                self.assertTrue(any(call.args[2] is not None and 0 < call.args[2] <= 25
                                    for call in annotator.call_args_list))
            finally:
                preview.close()

    def test_snapshot_stream_repeats_cached_jpeg_without_reencoding(self):
        source = np.zeros((220, 640, 3), dtype=np.uint8)
        view = (("bench", 42, 0, True), source)
        request = Mock()
        request.makefile.return_value = BytesIO(b"GET /stream.mjpg HTTP/1.0\r\n\r\n")
        packets, repeated = [], Event()

        def send(data):
            if data.startswith(b"--frame\r\n"):
                packets.append(data)
                if len(packets) == 2:
                    repeated.set()

        request.sendall.side_effect = send
        with patch("utils.mjpeg.ThreadingHTTPServer") as server, \
             patch("utils.mjpeg.annotate_preview", wraps=annotate_preview) as annotator:
            preview = MjpegPreview("127.0.0.1", 0, 20, lambda: view)
            handler = server.call_args.args[1]
            reader = Thread(target=handler, args=(request, ("127.0.0.1", 0), preview.server), daemon=True)
            reader.start()
            try:
                self.assertTrue(repeated.wait(3))
                self.assertEqual(packets[0], packets[1])
                self.assertIn(b"X-Frame-Seq: 42\r\n", packets[0])
                self.assertEqual(annotator.call_count, 1)
            finally:
                preview.close()
                reader.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
