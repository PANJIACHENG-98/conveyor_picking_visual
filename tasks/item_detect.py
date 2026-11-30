# coding: utf-8
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics import YOLO

from utils.camera import RGBDCamera, WINDOW_RGBD
from utils.config import PROJECT_ROOT, load_config
from utils.vision_utils import (
    TerminalKeyReader,
    clip_roi,
    detect_objects,
    draw_detections,
    draw_roi_box,
    fit_plane_and_normal,
    get_class_name,
    get_detection_center,
    is_remote_mode,
    make_box_point_cloud,
    make_rgbd_vis,
    visualize_plane_result,
)


# ============================================================
# 配置
# ============================================================

DEBUG_DIR = PROJECT_ROOT / "debug"
RESULT_IMAGE_PATH = DEBUG_DIR / "item.png"

MIN_DEPTH_M = 0.15
MAX_DEPTH_M = 2.00

# 检测框向内缩小比例，减少边缘背景干扰
BOX_SHRINK_RATIO = 0.05

PLANE_DISTANCE_THRESHOLD_M = 0.004
PLANE_MIN_POINTS = 100
PLANE_NUM_ITERATIONS = 1000

NORMAL_LENGTH_M = 0.10
PLANE_CENTER_RADIUS_M = 0.008
CAMERA_ORIGIN_RADIUS_M = 0.012
CAMERA_COORDINATE_SIZE_M = 0.12

WINDOW_RESULT = "Item Detection Result"

# ============================================================
# 模型加载
# ============================================================

def load_item_model(model_path=None, *, config=None):
    if config is None:
        config = load_config()
    camera = config["camera"]
    color_size = camera["profiles"][camera["active"]]["color"][:2]
    detection = config["detection"]
    if model_path is not None:
        return _warm_up_model(Path(model_path), color_size, detection)

    model = config["model"]
    weights = PROJECT_ROOT / model["weights"]
    if model["engine"] is not None:
        engine = PROJECT_ROOT / model["engine"]
        if engine.is_file():
            try:
                return _warm_up_model(engine, color_size, detection)
            except Exception as error:
                if not weights.is_file():
                    raise
                print(f"[WARN] TensorRT 引擎加载失败，使用 {weights.name}：{error}")
    return _warm_up_model(weights, color_size, detection)


@lru_cache(maxsize=1)
def _configure_cuda_nms():
    """Keep CUDA inference working with Jetson's CPU-only torchvision NMS."""
    if not torch.cuda.is_available():
        return

    from torchvision import ops

    if torch._C._dispatch_has_kernel_for_dispatch_key("torchvision::nms", "CUDA"):
        return

    from ultralytics.utils.nms import TorchNMS

    native_nms = ops.nms

    def nms(boxes, scores, iou_threshold):
        if boxes.is_cuda:
            if boxes.dtype in (torch.float16, torch.bfloat16):
                boxes, scores = boxes.float(), scores.float()
            return TorchNMS.nms(boxes, scores, iou_threshold)
        return native_nms(boxes, scores, iou_threshold)

    ops.nms = nms
    print("[ITEM] torchvision 缺少 CUDA NMS，CUDA 检测框使用 Ultralytics TorchNMS")


def _warm_up_model(model_path, color_size, detection):
    if not model_path.exists():
        raise FileNotFoundError(f"未找到 YOLO 权重：{model_path}")

    print(f"[ITEM] 正在加载 YOLO 模型：{model_path}")
    model = YOLO(str(model_path), task="detect")
    if model_path.suffix == ".pt":
        model.overrides["end2end"] = False

    _configure_cuda_nms()

    print("[ITEM] 开始预热模型")
    width, height = color_size
    dummy_image = np.zeros((height, width, 3), dtype=np.uint8)

    model.predict(
        source=dummy_image,
        conf=detection["conf_threshold"],
        iou=detection["iou_threshold"],
        agnostic_nms=True,
        verbose=False,
    )
    print(f"[ITEM] 推理设备：{model.predictor.device}")
    print(f"[ITEM] end2end={model.predictor.model.end2end}")

    print("[ITEM] 模型预热完成")
    return model
    
def save_and_show_detection_result(
    color_image,
    detections,
    class_names,
    selected_index,
    remote_mode,
    roi,
):
    """
    保存并显示目标检测结果。

    selected_index：
        最终抓取目标索引。
        如果为 None，则所有检测框均显示为绿色候选框。
    """
    detection_vis = draw_detections(
        image=color_image,
        detections=detections,
        class_names=class_names,
        selected_index=selected_index,
    )

    detection_vis = draw_roi_box(detection_vis, roi, "ITEM ROI")

    DEBUG_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if cv2.imwrite(
        str(RESULT_IMAGE_PATH),
        detection_vis,
    ):
        print(
            f"[SAVE] RGB 检测结果："
            f"{RESULT_IMAGE_PATH}"
        )
    else:
        print(
            f"[WARN] RGB 检测结果保存失败："
            f"{RESULT_IMAGE_PATH}"
        )

    if not remote_mode:
        cv2.imshow(
            WINDOW_RESULT,
            detection_vis,
        )

        cv2.waitKey(1)

def sort_detections_by_pick_priority(detections, image_shape):
    """按检测框中心到整张图底边中点的像素距离排序。"""
    height, width = image_shape[:2]
    bottom_center_x = width / 2.0

    def distance_squared(detection):
        center_x, center_y = get_detection_center(detection)
        return (center_x - bottom_center_x) ** 2 + (center_y - height) ** 2

    return sorted(detections, key=distance_squared)

# ============================================================
# 单次 item 检测任务
# ============================================================

def run_item_task(
    model,
    frame,
    roi,
    detection_settings,
    remote_mode=False,
    show_cloud=False,
    *,
    piston=None,
    save_debug=True,
):
    """Find the closest valid piston and return its point in camera coordinates."""
    piston = piston or {}
    nominal_radius_mm = piston.get("nominal_radius_mm")
    tolerance_percent = piston.get("radius_tolerance_percent")
    radius_range_m = None
    if nominal_radius_mm is not None and tolerance_percent is not None:
        tolerance_mm = nominal_radius_mm * (tolerance_percent / 100)
        radius_range_m = (
            (nominal_radius_mm - tolerance_mm) / 1000,
            (nominal_radius_mm + tolerance_mm) / 1000,
        )

    color_image, depth_image, camera_k, distortion, depth_scale_m = frame
    frame_detections = detect_objects(model=model, image=color_image, **detection_settings)

    x1, y1, x2, y2 = clip_roi(roi, color_image.shape)
    detections = []
    for detection in sort_detections_by_pick_priority(frame_detections, color_image.shape):
        center_x, center_y = get_detection_center(detection)
        if x1 <= center_x < x2 and y1 <= center_y < y2:
            box = np.clip(detection["bbox_xyxy"], [x1, y1, x1, y1], [x2, y2, x2, y2])
            detections.append({**detection, "bbox_xyxy": box, "original_box": detection["bbox_xyxy"]})

    print(f"[ITEM] ROI 内候选数：{len(detections)}")
    if frame_detections and not detections:
        failure = "outside_roi"
    elif not frame_detections:
        failure = "no_target"
    else:
        failure = "no_valid_plane"

    for index, detection in enumerate(detections):
        pcd_roi, used_box = make_box_point_cloud(
            color_image=color_image,
            depth_image=depth_image,
            depth_scale_m=depth_scale_m,
            camera_k=camera_k,
            distortion=distortion,
            box_xyxy=detection["bbox_xyxy"],
            box_shrink_ratio=BOX_SHRINK_RATIO,
            min_depth_m=MIN_DEPTH_M,
            max_depth_m=MAX_DEPTH_M,
        )
        if used_box is None or not len(pcd_roi.points):
            continue

        left, top, right, bottom = used_box
        depth_coverage = len(pcd_roi.points) / ((right - left) * (bottom - top))
        if depth_coverage < piston.get("min_depth_coverage", 0.35):
            print(f"[ITEM] 候选 {index} 深度有效比例不足：{depth_coverage:.3f}")
            continue

        plane = fit_plane_and_normal(
            pcd=pcd_roi,
            distance_threshold_m=PLANE_DISTANCE_THRESHOLD_M,
            min_points=PLANE_MIN_POINTS,
            num_iterations=PLANE_NUM_ITERATIONS,
        )
        if plane is None:
            continue

        inlier_ratio = plane["inlier_count"] / len(pcd_roi.points)
        radius = float(plane["radius"])
        center = plane["center"]
        if (
            inlier_ratio < piston.get("min_plane_inlier_ratio", 0.5)
            or not np.isfinite(center).all()
            or center[2] <= 0
            or not np.isfinite(radius)
            or radius <= 0
        ):
            print(f"[ITEM] 候选 {index} 平面质量不足：内点比例 {inlier_ratio:.3f}")
            continue

        if radius_range_m is not None and not radius_range_m[0] <= radius <= radius_range_m[1]:
            lower_m, upper_m = radius_range_m
            print(
                f"[ITEM] 候选 {index} 半径超差：实测 {radius * 1000:.2f} mm，"
                f"允许 {lower_m * 1000:.2f}–{upper_m * 1000:.2f} mm"
            )
            failure = "radius_out_of_range"
            continue

        result = {
            "msg": "ok",
            "xyz": [float(value) for value in center],
            "radius": radius,
            "nominal_radius_m": nominal_radius_mm / 1000 if nominal_radius_mm is not None else None,
            "quality": {
                "confidence": detection["confidence"],
                "depth_coverage": depth_coverage,
                "plane_inlier_ratio": inlier_ratio,
            },
            "candidate": {
                "class_id": detection["class_id"],
                "bbox_xyxy": [float(value) for value in detection["original_box"]],
            },
        }

        if save_debug:
            save_and_show_detection_result(color_image, detections, model.names, index, remote_mode, roi)
        if show_cloud and not remote_mode:
            class_name = get_class_name(model.names, detection["class_id"])
            visualize_plane_result(
                result=plane,
                title=f"ROI {index}: {class_name}",
                normal_length_m=NORMAL_LENGTH_M,
                plane_center_radius_m=PLANE_CENTER_RADIUS_M,
                camera_origin_radius_m=CAMERA_ORIGIN_RADIUS_M,
                camera_coordinate_size_m=CAMERA_COORDINATE_SIZE_M,
            )
        return result

    if save_debug:
        save_and_show_detection_result(color_image, detections, model.names, None, remote_mode, roi)
    return {"msg": failure, "xyz": None, "radius": None}


# ============================================================
# 独立测试
# ============================================================

def main():
    config = load_config()
    camera_config = config["camera"]
    profile = camera_config["profiles"][camera_config["active"]]
    display = config["display"]
    remote_mode = is_remote_mode(display["remote_mode"])
    model = load_item_model(config=config)

    print("[INFO] 空格或 Enter：执行 item 检测")
    print("[INFO] q 或 Esc：退出")

    try:
        with RGBDCamera(camera_config) as camera, TerminalKeyReader(enabled=remote_mode) as terminal:
            print(f"[INFO] 相机已启动：{camera.name}")
            while True:
                frame = camera.read()
                if frame is None:
                    continue

                if remote_mode:
                    key = terminal.read_key()
                else:
                    cv2.imshow(WINDOW_RGBD, make_rgbd_vis(frame.color, frame.depth, display["scale"]))
                    key = chr(cv2.waitKey(1) & 0xFF)

                if key in ("q", "Q", "\x1b"):
                    break
                if key in (" ", "\r", "\n"):
                    result = run_item_task(
                        model, frame, profile["item_roi"], config["detection"],
                        remote_mode=remote_mode, show_cloud=display["show_point_cloud"],
                        piston=config["piston"],
                    )
                    print(f"[ITEM FINAL] {result}")
    finally:
        if not remote_mode:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
