# coding: utf-8
# 活塞检测与三维上表面测量
# 输入 YOLO 模型、BGR 彩色图、对齐深度图和活塞 ROI。先在整图检测，再以框中心是否落在 ROI 内筛选候选。
# 把候选框内的有效深度反投影成点云，用 RANSAC 拟合主平面，并检查有效深度比例和平面内点比例。
# 旧任务 0 优先尝试靠近图像底边中点的候选，返回第一个合格项。旧半径用平面内距离的 95% 分位数估计。
# V1 对候选的上表面圆形轮廓逐个拟合，按实测半径与先验半径的偏差筛选，返回合格列表及质量信息。
# 本模块输出相机坐标中的中心和半径，单位为米。python -m tasks.item_detect 可独立查看检测效果。

from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics import YOLO

from utils.camera import RGBDCamera, WINDOW_RGBD
from utils.config import PISTON_FITTING_DEFAULTS, PROJECT_ROOT, load_config, piston_fitting_settings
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
    model.vision_weights_path = model_path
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
    return detection_vis


def bottom_center_distance_squared(detection, image_shape):
    """检测框中心到整张彩色图底边中点的欧式距离平方，单位为像素平方。"""
    height, width = image_shape[:2]
    center_x, center_y = get_detection_center(detection)
    return (center_x - width / 2) ** 2 + (center_y - height) ** 2

# ============================================================
# 单次 item 检测任务
# ============================================================

def plane_basis(normal):
    """Return two orthonormal axes spanning the fitted plane."""
    axis = np.eye(3)[np.argmin(np.abs(normal))]
    axis = np.cross(normal, axis)
    axis /= np.linalg.norm(axis)
    return np.column_stack((axis, np.cross(normal, axis)))


def fit_piston_rim(
    plane, *, direction_count=PISTON_FITTING_DEFAULTS["circle_direction_count"],
    min_hull_points=PISTON_FITTING_DEFAULTS["min_circle_hull_points"],
):
    """Return the fitted center, radius and relative outline residual."""
    basis = plane_basis(plane["normal"])
    center = plane["center"]
    points = (np.asarray(plane["plane_pcd"].points) - center) @ basis
    hull = cv2.convexHull(points.astype(np.float32)).reshape(-1, 2)
    if len(hull) < min_hull_points:
        return None
    angles = np.arange(direction_count) * (2 * np.pi / direction_count)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    # For a circle each tangent is exactly one radius away from its center.
    support = (hull @ directions.T).max(axis=0)
    design = np.column_stack((directions, np.ones(len(angles))))
    fit = np.linalg.lstsq(design, support, rcond=None)[0]
    radius = float(fit[2])
    if not np.isfinite(fit).all() or radius <= 0:
        return None
    residual = float(np.max(np.abs(design @ fit - support)) / radius)
    return center + basis @ fit[:2], radius, residual


def project_piston_rim(center, radius, normal, camera_k, distortion):
    """Project the 3D circle and its center onto the original BGR image."""
    angles = np.arange(64) * (2 * np.pi / 64)
    unit_circle = np.column_stack((np.cos(angles), np.sin(angles)))
    rim = center + radius * (unit_circle @ plane_basis(normal).T)
    points = np.vstack((center, rim))
    if not np.isfinite(points).all() or np.any(points[:, 2] <= 0):
        return None

    zero = np.zeros(3)
    pixels, _ = cv2.projectPoints(points, zero, zero, camera_k, distortion)
    pixels = np.rint(pixels.reshape(-1, 2))
    if not np.isfinite(pixels).all() or np.any(np.abs(pixels) > np.iinfo(np.int32).max):
        return None
    pixels = pixels.astype(np.int32)
    return tuple(pixels[0]), pixels[1:]


def run_item_task(
    model, frame, roi, detection_settings, remote_mode=False, show_cloud=False,
    *, piston=None, save_debug=True, v1_tolerance_pct=None, max_circle_residual_ratio=None,
    on_image=None, include_plane_clouds=False,
):
    """Legacy selects the first candidate. V1 measures all distinguishable top faces."""
    piston = piston or {}
    v1 = v1_tolerance_pct is not None
    nominal_mm = piston.get("nominal_radius_mm")
    tolerance = v1_tolerance_pct if v1 else piston.get("radius_tolerance_percent")
    fitting = piston_fitting_settings(piston)
    min_plane_ratio = fitting["min_plane_inlier_ratio"]
    if max_circle_residual_ratio is None:
        max_circle_residual_ratio = fitting["max_circle_residual_ratio"]
    color_image, depth_image, camera_k, distortion, scale = frame
    all_boxes = detect_objects(model=model, image=color_image, **detection_settings)
    bounds = clip_roi(roi, color_image.shape)
    x1, y1, x2, y2 = bounds
    boxes = []
    for box in all_boxes:
        x, y = get_detection_center(box)
        if x1 <= x < x2 and y1 <= y < y2:
            boxes.append(box)
    if not v1:
        boxes.sort(key=lambda box: bottom_center_distance_squared(box, color_image.shape))

    failure = "no_valid_plane" if boxes else ("outside_roi" if all_boxes else "no_target")
    candidates, checks, rim_overlays = [], [], []
    for index, detection in enumerate(boxes):
        original = detection["bbox_xyxy"]
        clipped = np.clip(original, [x1, y1, x1, y1], [x2, y2, x2, y2])
        check = {"bbox_xyxy": [float(n) for n in original], "confidence": detection["confidence"],
                 "reason": "no_valid_plane"}
        checks.append(check)
        if v1 and (not np.array_equal(original, clipped) or
                   original[0] <= 0 or original[1] <= 0 or
                   original[2] >= color_image.shape[1] or original[3] >= color_image.shape[0]):
            check["reason"] = "clipped_box"
            continue
        pcd, used_box = make_box_point_cloud(
            color_image, depth_image, scale, camera_k, distortion, clipped,
            0 if v1 else fitting["legacy_box_shrink_ratio"],
            fitting["min_depth_m"], fitting["max_depth_m"],
        )
        if used_box is None or not len(pcd.points):
            check["reason"] = "missing_depth"
            continue
        left, top, right, bottom = used_box
        coverage = len(pcd.points) / ((right - left) * (bottom - top))
        check["depth_coverage"] = coverage
        if coverage < fitting["min_depth_coverage"]:
            check["reason"] = "depth_coverage_low"
            continue
        plane = fit_plane_and_normal(
            pcd, fitting["plane_distance_threshold_mm"] / 1000, fitting["min_plane_points"],
            fitting["ransac_iterations"], ransac_n=fitting["ransac_sample_points"],
        )
        if plane is None:
            continue
        ratio = plane["inlier_count"] / len(pcd.points)
        check["plane_inlier_ratio"] = ratio
        check["min_plane_inlier_ratio"] = min_plane_ratio
        if ratio < min_plane_ratio:
            check["reason"] = "plane_inliers_low"
            continue
        center, radius = plane["center"], float(plane["radius"])
        if v1:
            check["max_circle_residual_ratio"] = max_circle_residual_ratio
            measured = fit_piston_rim(
                plane, direction_count=fitting["circle_direction_count"],
                min_hull_points=fitting["min_circle_hull_points"],
            )
            if measured is None:
                check["reason"] = "incomplete_outline"
                continue
            center, radius, residual = measured
            check["circle_residual_ratio"] = residual
            projection = project_piston_rim(center, radius, plane["normal"], camera_k, distortion)
            if projection is not None:
                rim_overlays.append((check, projection))
            if residual > max_circle_residual_ratio:
                check["reason"] = "circle_residual_high"
                continue
        if not np.isfinite(center).all() or center[2] <= 0 or not np.isfinite(radius) or radius <= 0:
            continue
        check["measured_radius_m"] = radius
        if nominal_mm is not None and tolerance is not None:
            nominal = nominal_mm / 1000
            deviation = abs(radius - nominal) / nominal * 100
            check.update(nominal_radius_m=nominal, deviation_pct=deviation, size_tolerance_pct=tolerance)
            if deviation > tolerance and not np.isclose(deviation, tolerance, rtol=0, atol=1e-12):
                check["reason"] = failure = "radius_out_of_range"
                continue
        check["reason"] = "ok"
        result = {
            "msg": "ok", "xyz": center.tolist(), "radius": radius,
            "nominal_radius_m": nominal_mm / 1000 if nominal_mm is not None else None,
            "quality": {"confidence": detection["confidence"], "depth_coverage": coverage, "plane_inlier_ratio": ratio},
            "candidate": {"class_id": detection["class_id"], "bbox_xyxy": check["bbox_xyxy"]},
        }
        if include_plane_clouds:
            result["plane_clouds"] = (pcd, plane["plane_pcd"])
        candidates.append(result)
        if v1:
            continue
        if save_debug:
            image = save_and_show_detection_result(color_image, boxes, model.names, index, remote_mode, roi)
            if on_image is not None:
                on_image(image)
        if show_cloud and not remote_mode:
            visualize_plane_result(
                result=plane, title=f"ROI {index}: {get_class_name(model.names, detection['class_id'])}",
                normal_length_m=NORMAL_LENGTH_M, plane_center_radius_m=PLANE_CENTER_RADIUS_M,
                camera_origin_radius_m=CAMERA_ORIGIN_RADIUS_M, camera_coordinate_size_m=CAMERA_COORDINATE_SIZE_M,
            )
        return result

    if v1:
        labels = {
            "ok": "3D OK", "clipped_box": "CLIPPED", "missing_depth": "NO DEPTH",
            "depth_coverage_low": "LOW DEPTH", "no_valid_plane": "NO PLANE",
            "incomplete_outline": "RIM NO FIT", "radius_out_of_range": "RADIUS FAIL",
        }
        status_by_box = {}
        for check in checks:
            reason = check["reason"]
            if reason == "plane_inliers_low":
                label = f'PLANE {check["plane_inlier_ratio"]:.0%} / {min_plane_ratio:.0%}'
            elif reason == "circle_residual_high":
                label = f'RIM {check["circle_residual_ratio"]:.1%} / {max_circle_residual_ratio:.1%}'
            else:
                label = labels[reason]
            status_by_box[tuple(check["bbox_xyxy"])] = label
        display_boxes = [{**box, "status": status_by_box.get(tuple(box["bbox_xyxy"]), "OUTSIDE")}
                         for box in all_boxes]
        overlay = draw_detections(color_image, display_boxes, model.names, bbox_center_as_cross=True)
        draw_roi_box(overlay, roi, "ITEM ROI")
        for check, (pixel_center, contour) in rim_overlays:
            if check["reason"] == "ok":
                cv2.polylines(overlay, [contour], True, (255, 255, 0), 2, cv2.LINE_AA)
                cv2.circle(overlay, pixel_center, 5, (0, 0, 255), cv2.FILLED, cv2.LINE_AA)
            else:
                cv2.polylines(overlay, [contour], True, (0, 165, 255), 1, cv2.LINE_AA)
        message = None
        reasons = {check["reason"] for check in checks}
        if reasons == {"plane_inliers_low"}:
            best = max(check["plane_inlier_ratio"] for check in checks)
            message = f"活塞上表面平面内点率不足（最高 {best:.1%}，要求至少 {min_plane_ratio:.0%}）"
        elif reasons and reasons <= {"incomplete_outline", "circle_residual_high"}:
            residuals = [check["circle_residual_ratio"] for check in checks if "circle_residual_ratio" in check]
            if residuals:
                message = f"活塞圆轮廓偏差过大（最低 {min(residuals):.1%}，上限 {max_circle_residual_ratio:.1%}）"
            else:
                message = "活塞外缘点不足或无法拟合为圆"
        return {"msg": "ok" if candidates else failure, "candidates": candidates, "checks": checks,
                "image": overlay, "message": message}
    if save_debug:
        image = save_and_show_detection_result(color_image, boxes, model.names, None, remote_mode, roi)
        if on_image is not None:
            on_image(image)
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
