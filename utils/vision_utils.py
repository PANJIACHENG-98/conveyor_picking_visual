# coding: utf-8
# 视觉任务共用的推理、点云与绘图工具
# 封装 YOLO 推理与类别筛选，将结果整理为 bbox_xyxy、置信度和类别 ID。
# 对 ROI 做边界裁剪，在局部图像检测后将检测框换回整图像素坐标，并绘制检测框和中心红点。
# 把原始深度乘比例换算为米，用相机内参和畸变参数反投影成三维点云，再用 RANSAC 拟合平面。
# 还提供彩色与深度拼图、点云调试显示，以及终端快捷键读取。

import os
import select
import sys

import cv2
import numpy as np
import open3d as o3d


# ============================================================
# 本地 / 远程运行模式
# ============================================================

def is_remote_mode(force_remote_mode=None):
    if force_remote_mode is not None:
        return force_remote_mode

    if os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_TTY"):
        return True

    if os.name != "nt":
        return not bool(
            os.environ.get("DISPLAY")
            or os.environ.get("WAYLAND_DISPLAY")
        )

    return False


class TerminalKeyReader:
    """
    远程终端非阻塞读取按键。

    空格 / Enter：触发拍照处理
    q / Esc：退出
    """

    def __init__(self, enabled):
        self.enabled = enabled
        self.fd = None
        self.old_settings = None

    def __enter__(self):
        if not self.enabled or os.name == "nt":
            return self

        if not sys.stdin.isatty():
            print("[WARN] stdin 不是交互式终端，无法监听按键")
            return self

        import termios
        import tty

        self.fd = sys.stdin.fileno()
        self.old_settings = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self.old_settings is not None and self.fd is not None:
            import termios

            termios.tcsetattr(
                self.fd,
                termios.TCSADRAIN,
                self.old_settings,
            )

    def read_key(self):
        if not self.enabled:
            return None

        if os.name == "nt":
            import msvcrt

            return msvcrt.getwch() if msvcrt.kbhit() else None

        if not sys.stdin.isatty():
            return None

        ready, _, _ = select.select([sys.stdin], [], [], 0)

        return sys.stdin.read(1) if ready else None


def depth_to_vis(depth_image):
    depth_8u = cv2.convertScaleAbs(depth_image, alpha=0.05)

    return cv2.applyColorMap(
        depth_8u,
        cv2.COLORMAP_JET,
    )


def make_rgbd_vis(color_image, depth_image, display_scale=0.75):
    depth_vis = depth_to_vis(depth_image)

    if depth_vis.shape[:2] != color_image.shape[:2]:
        depth_vis = cv2.resize(
            depth_vis,
            (color_image.shape[1], color_image.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )

    combined = np.hstack((color_image, depth_vis))

    if display_scale != 1.0:
        combined = cv2.resize(
            combined,
            None,
            fx=display_scale,
            fy=display_scale,
            interpolation=cv2.INTER_AREA,
        )

    return combined


# ============================================================
# YOLO 检测
# ============================================================

def get_class_name(class_names, class_id):
    if isinstance(class_names, dict):
        return class_names.get(class_id, str(class_id))

    if isinstance(class_names, list) and 0 <= class_id < len(class_names):
        return class_names[class_id]

    return str(class_id)


def detect_objects(
    model,
    image,
    conf_threshold,
    iou_threshold,
    target_class_ids=None,
):
    result = model.predict(
        source=image,
        conf=conf_threshold,
        iou=iou_threshold,
        agnostic_nms=True,
        verbose=False,
    )[0]

    detections = []

    if result.boxes is None or len(result.boxes) == 0:
        return detections

    boxes = result.boxes.xyxy.cpu().numpy()
    scores = result.boxes.conf.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy().astype(int)

    for box, score, class_id in zip(boxes, scores, classes):
        if target_class_ids is not None and class_id not in target_class_ids:
            continue

        detections.append(
            {
                "bbox_xyxy": box,
                "confidence": float(score),
                "class_id": int(class_id),
            }
        )

    return detections


def clip_roi(roi, image_shape):
    height, width = image_shape[:2]
    if roi is None:
        return [0, 0, width, height]
    x1, y1, x2, y2 = [int(value) for value in roi]
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(x1 + 1, min(x2, width))
    y2 = max(y1 + 1, min(y2, height))
    return [x1, y1, x2, y2]


def draw_roi_box(image, roi, label):
    if roi is None:
        return image
    x1, y1, x2, y2 = clip_roi(roi, image.shape)
    cv2.rectangle(image, (x1, y1), (x2, y2), (255, 0, 0), 2)
    cv2.putText(image, label, (x1, max(25, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2, cv2.LINE_AA)
    return image


def get_detection_center(detection):
    x1, y1, x2, y2 = detection["bbox_xyxy"]
    return [(float(x1) + float(x2)) / 2.0, (float(y1) + float(y2)) / 2.0]


def detect_objects_in_roi(model, image, roi, conf_threshold, iou_threshold, target_class_ids=None):
    x1, y1, x2, y2 = clip_roi(roi, image.shape)
    detections = detect_objects(model=model, image=image[y1:y2, x1:x2], conf_threshold=conf_threshold, iou_threshold=iou_threshold, target_class_ids=target_class_ids)

    for detection in detections:
        box = np.asarray(detection["bbox_xyxy"], dtype=np.float64).copy()
        box[[0, 2]] += x1
        box[[1, 3]] += y1
        detection["bbox_xyxy"] = box

    return detections
    
def draw_detections(
    image,
    detections,
    class_names,
    selected_index=None,
    *,
    bbox_center_as_cross=False,
):
    """
    绘制检测框，中心点可用白色十字标记以区别于拟合圆心。

    颜色约定：
        绿色：普通候选目标
        红色：最终选中的抓取目标
    """
    vis = image.copy()
    centers = []

    for index, detection in enumerate(detections):
        x1, y1, x2, y2 = detection["bbox_xyxy"]
        center_x, center_y = get_detection_center(detection)
        centers.append((round(center_x), round(center_y)))
        score = detection["confidence"]

        class_name = get_class_name(
            class_names,
            detection["class_id"],
        )

        x1, y1 = int(round(x1)), int(round(y1))
        x2, y2 = int(round(x2)), int(round(y2))

        if index == selected_index:
            color = (0, 0, 255)
            status = "SELECTED"
            thickness = 3
        else:
            color = (0, 255, 0)
            status = detection.get("status", "candidate")
            thickness = 2

        cv2.rectangle(
            vis,
            (x1, y1),
            (x2, y2),
            color,
            thickness,
        )

        cv2.putText(
            vis,
            f"{index}: {class_name} {score:.3f} {status}",
            (x1, max(25, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA,
        )

    for center in centers:
        if bbox_center_as_cross:
            cv2.drawMarker(vis, center, (255, 255, 255), cv2.MARKER_CROSS, 10, 1, cv2.LINE_AA)
        else:
            cv2.circle(vis, center, 5, (0, 0, 255), cv2.FILLED, cv2.LINE_AA)

    return vis

# ============================================================
# ROI 点云恢复
# ============================================================

def shrink_box(box_xyxy, image_width, image_height, ratio):
    x1, y1, x2, y2 = [float(value) for value in box_xyxy]
    width, height = x2 - x1, y2 - y1

    x1 += width * ratio
    x2 -= width * ratio
    y1 += height * ratio
    y2 -= height * ratio

    x1 = max(0, min(int(round(x1)), image_width - 1))
    x2 = max(1, min(int(round(x2)), image_width))
    y1 = max(0, min(int(round(y1)), image_height - 1))
    y2 = max(1, min(int(round(y2)), image_height))

    if x2 <= x1 or y2 <= y1:
        return None

    return x1, y1, x2, y2


def make_box_point_cloud(
    color_image,
    depth_image,
    depth_scale_m,
    camera_k,
    distortion,
    box_xyxy,
    box_shrink_ratio,
    min_depth_m,
    max_depth_m,
):
    image_height, image_width = color_image.shape[:2]

    box = shrink_box(
        box_xyxy=box_xyxy,
        image_width=image_width,
        image_height=image_height,
        ratio=box_shrink_ratio,
    )

    if box is None:
        return o3d.geometry.PointCloud(), None

    x1, y1, x2, y2 = box

    depth_roi = depth_image[y1:y2, x1:x2]
    color_roi = color_image[y1:y2, x1:x2]

    u_grid, v_grid = np.meshgrid(
        np.arange(x1, x2, dtype=np.float64),
        np.arange(y1, y2, dtype=np.float64),
    )

    depth_m = depth_roi.astype(np.float64) * depth_scale_m

    valid = (
        (depth_m >= min_depth_m)
        &
        (depth_m <= max_depth_m)
    )

    if not np.any(valid):
        return o3d.geometry.PointCloud(), box

    u = u_grid[valid]
    v = v_grid[valid]
    z = depth_m[valid]

    pixels = np.column_stack((u, v)).reshape(-1, 1, 2)

    normalized_points = cv2.undistortPoints(
        pixels,
        camera_k,
        distortion,
    ).reshape(-1, 2)

    x = normalized_points[:, 0] * z
    y = normalized_points[:, 1] * z

    points = np.column_stack((x, y, z))
    colors = color_roi[valid][:, ::-1].astype(np.float64) / 255.0

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    return pcd, box


# ============================================================
# 平面拟合与反向法向量
# ============================================================
def fit_plane_and_normal(
    pcd,
    distance_threshold_m,
    min_points,
    num_iterations,
    *,
    ransac_n=3,
):
    """
    使用 RANSAC 拟合 ROI 主平面。

    法向量约定：
        ROI 平面 z 轴 = 拟合法向量
        ROI 平面 z 轴与相机坐标系 +Z 反向

    半径定义：
        平面内点相对于平面中心的平面内距离的 95% 分位数。
        使用分位数而不是最大值，避免少量离群点影响结果。
    """
    if len(pcd.points) < min_points:
        return None

    plane_model, inliers = pcd.segment_plane(
        distance_threshold=distance_threshold_m,
        ransac_n=ransac_n,
        num_iterations=num_iterations,
    )

    plane_pcd = pcd.select_by_index(inliers)
    plane_points = np.asarray(plane_pcd.points)

    if len(plane_points) < min_points:
        return None

    plane_model = np.asarray(plane_model, dtype=np.float64)

    normal = plane_model[:3].copy()
    normal /= np.linalg.norm(normal) + 1e-12

    camera_z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    dot_value = float(np.dot(normal, camera_z))

    # 强制法向量与相机 +Z 反向
    if dot_value > 0.0:
        normal = -normal
        plane_model = -plane_model
        dot_value = -dot_value

    center = plane_points.mean(axis=0)

    # ========================================================
    # 计算拟合平面的有效半径
    # ========================================================

    offsets = plane_points - center

    # 去除点到中心偏移量中的法向分量，只保留平面内分量
    normal_components = np.outer(
        offsets @ normal,
        normal,
    )

    plane_offsets = offsets - normal_components

    plane_distances = np.linalg.norm(
        plane_offsets,
        axis=1,
    )

    radius = float(
        np.percentile(
            plane_distances,
            95,
        )
    )

    angle_to_camera_z_deg = float(
        np.degrees(
            np.arccos(
                np.clip(
                    dot_value,
                    -1.0,
                    1.0,
                )
            )
        )
    )

    angle_to_negative_camera_z_deg = float(
        np.degrees(
            np.arccos(
                np.clip(
                    -dot_value,
                    -1.0,
                    1.0,
                )
            )
        )
    )

    return {
        "plane_model": plane_model,
        "normal": normal,
        "center": center,
        "radius": radius,
        "plane_pcd": plane_pcd,
        "inlier_count": len(inliers),
        "normal_camera_z_dot": dot_value,
        "normal_camera_z_angle_deg": angle_to_camera_z_deg,
        "normal_negative_camera_z_angle_deg": angle_to_negative_camera_z_deg,
    }


# ============================================================
# Open3D 可视化
# ============================================================

def make_line_set(points, lines, color):
    line_set = o3d.geometry.LineSet()

    line_set.points = o3d.utility.Vector3dVector(
        np.asarray(points, dtype=np.float64)
    )

    line_set.lines = o3d.utility.Vector2iVector(
        np.asarray(lines, dtype=np.int32)
    )

    line_set.colors = o3d.utility.Vector3dVector(
        np.tile(
            np.asarray(color, dtype=np.float64),
            (len(lines), 1),
        )
    )

    return line_set


def make_normal_line(center, normal, length):
    return make_line_set(
        points=[center, center + normal * length],
        lines=[[0, 1]],
        color=[1.0, 0.0, 0.0],
    )


def make_sphere(center, radius, color):
    sphere = o3d.geometry.TriangleMesh.create_sphere(
        radius=radius
    )

    sphere.translate(center)
    sphere.paint_uniform_color(color)

    return sphere


def visualize_plane_result(
    result,
    title,
    normal_length_m,
    plane_center_radius_m,
    camera_origin_radius_m,
    camera_coordinate_size_m,
):
    """
    显示：
        绿色点云：ROI 拟合平面
        红线：ROI 平面反向法线
        紫球：ROI 平面中心
        蓝球：相机位置 (0, 0, 0)
        原点坐标系：相机坐标系
    """

    plane_pcd = result["plane_pcd"]
    center = result["center"]
    normal = result["normal"]

    plane_pcd.paint_uniform_color([0.0, 1.0, 0.0])

    normal_line = make_normal_line(
        center=center,
        normal=normal,
        length=normal_length_m,
    )

    center_sphere = make_sphere(
        center=center,
        radius=plane_center_radius_m,
        color=[1.0, 0.0, 1.0],
    )

    camera_origin = np.array(
        [0.0, 0.0, 0.0],
        dtype=np.float64,
    )

    camera_sphere = make_sphere(
        center=camera_origin,
        radius=camera_origin_radius_m,
        color=[0.0, 0.0, 1.0],
    )

    camera_coordinate_frame = (
        o3d.geometry.TriangleMesh.create_coordinate_frame(
            size=camera_coordinate_size_m,
            origin=camera_origin,
        )
    )

    o3d.visualization.draw_geometries(
        [
            plane_pcd,
            normal_line,
            center_sphere,
            camera_sphere,
            camera_coordinate_frame,
        ],
        window_name=title,
    )