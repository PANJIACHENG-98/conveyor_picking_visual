# coding: utf-8
import cv2
import numpy as np
import open3d as o3d

from tasks.item_detect import load_item_model
from utils.camera import RGBDCamera, WINDOW_RGBD
from utils.config import PROJECT_ROOT, load_config
from utils.vision_utils import (
    TerminalKeyReader,
    clip_roi,
    detect_objects_in_roi,
    draw_detections,
    draw_roi_box,
    get_detection_center,
    is_remote_mode,
    make_rgbd_vis,
)

# ============================================================
# 配置
# ============================================================

RESULT_PATH = PROJECT_ROOT / "debug" / "tag.png"

MIN_DEPTH_M, MAX_DEPTH_M = 0.15, 2.00

ROI_POINT_RADIUS = 0.006
NEXT_ROI_POINT_RADIUS = 0.014
TAG_CENTER_RADIUS = 0.004

WINDOW_RESULT = "AprilTag Box Result"
EXPECTED_TAG_IDS = {0, 1, 2, 3}

# RGB 显示专用散点布局：
# 原始区域为 2 行 × 5 列，四周等间距扩充一圈后为 4 行 × 7 列
GRID_BASE_COL_COUNT = 5
GRID_EXPAND_RING = 1

# False：只给原始两行标文字，避免画面过于拥挤
# True：给扩展后的 4 × 7 全部散点标文字
SHOW_ALL_GRID_LABELS = False

ROI_SAVE_DIR = PROJECT_ROOT / "debug" / "tag_rois"
ROI_WARP_WIDTH = 160
ROI_WARP_HEIGHT = 120

GRID_COLS = 6
GRID_ROWS = 3

# 为避免边框、AprilTag 和青色网格影响检测，只判断 ROI 内部区域
ROI_INNER_MARGIN_RATIO = 0.12

# 银色金属初始阈值，后续可以根据保存的 ROI 图片继续微调
METAL_MAX_SATURATION = 70
METAL_MIN_VALUE = 55
METAL_MAX_VALUE = 245
METAL_MIN_RATIO = 0.16
METAL_MIN_EDGE_RATIO = 0.025
METAL_MIN_GRAY_STD = 15.0


PLANE_DISTANCE_THRESHOLD_M = 0.003
PLANE_MIN_POINTS = 30
PLANE_NUM_ITERATIONS = 500

# 仅当 1、2、3、4 全部成功定位时更新
LAST_FULL_TAG_CENTERS = {}


def grid_index_to_row_col(grid_index, col_count=6):
    row = grid_index // col_count
    col = grid_index % col_count
    return row, col


def build_order_maps(check_order):
    """
    返回：
        order_to_grid: 第几个检查 -> 对应哪个 grid_index
        grid_to_order: 某个 grid_index -> 它在第几个检查
    """
    order_to_grid = list(check_order)
    grid_to_order = {grid_index: order_index for order_index, grid_index in enumerate(check_order)}
    return order_to_grid, grid_to_order

def draw_roi_order_labels(image, rgb_scatter_grid, check_order):
    """
    在每个 ROI 中心显示真实放置顺序编号。
    显示内容例如：
        0, 1, 2...
    或者：
        roi_0, roi_1...
    """
    if rgb_scatter_grid is None:
        return image

    result_image = image.copy()
    _, grid_to_order = build_order_maps(check_order)

    row_count = len(rgb_scatter_grid) - 1
    col_count = len(rgb_scatter_grid[0]) - 1

    for row in range(row_count):
        for col in range(col_count):
            grid_index = row * col_count + col
            order_index = grid_to_order.get(grid_index, None)

            if order_index is None:
                continue

            corners = np.array([
                rgb_scatter_grid[row][col]["pixel"],
                rgb_scatter_grid[row][col + 1]["pixel"],
                rgb_scatter_grid[row + 1][col + 1]["pixel"],
                rgb_scatter_grid[row + 1][col]["pixel"],
            ], dtype=np.float64)

            center = np.round(corners.mean(axis=0)).astype(np.int32)

            cv2.putText(
                result_image,
                f"{order_index}",
                (int(center[0]) - 10, int(center[1]) + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

    return result_image

# ============================================================
# AprilTag 16h5
# ============================================================

def create_detector():
    if not hasattr(cv2, "aruco"):
        raise RuntimeError("当前 OpenCV 缺少 cv2.aruco，请安装 opencv-contrib-python")
    if not hasattr(cv2.aruco, "DICT_APRILTAG_16h5"):
        raise RuntimeError("当前 OpenCV 不支持 DICT_APRILTAG_16h5")

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_16h5)

    parameters = cv2.aruco.DetectorParameters()

    # ========================================================
    # 远距离小尺寸 AprilTag 优化
    # ========================================================

    # 默认值通常为 0.03。
    # 降低后，允许更小的标签轮廓进入识别流程。
    parameters.minMarkerPerimeterRate = 0.010

    # 保留最大标签限制。
    parameters.maxMarkerPerimeterRate = 4.0

    # 扩大自适应阈值搜索范围。
    # 对光照不均匀、标签较小的场景更友好。
    parameters.adaptiveThreshWinSizeMin = 3
    parameters.adaptiveThreshWinSizeMax = 35
    parameters.adaptiveThreshWinSizeStep = 4
    parameters.adaptiveThreshConstant = 7

    # 使用亚像素角点优化，提高角点精度。
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    parameters.cornerRefinementWinSize = 3
    parameters.cornerRefinementMaxIterations = 30
    parameters.cornerRefinementMinAccuracy = 0.05

    if hasattr(cv2.aruco, "ArucoDetector"):
        return cv2.aruco.ArucoDetector(dictionary, parameters)

    return dictionary, parameters


def detect_tags(image, detector, roi):
    x1, y1, x2, y2 = clip_roi(roi, image.shape)
    gray = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)

    if hasattr(detector, "detectMarkers"):
        corners, ids, _ = detector.detectMarkers(gray)
    else:
        dictionary, parameters = detector
        corners, ids, _ = cv2.aruco.detectMarkers(gray, dictionary, parameters=parameters)

    if ids is None:
        return [], []

    filtered = []
    for tag_id, tag_corners in zip(ids.flatten(), corners):
        tag_id = int(tag_id)
        if tag_id not in EXPECTED_TAG_IDS:
            continue
        points = tag_corners.reshape(4, 2).astype(np.float64)
        points[:, 0] += x1
        points[:, 1] += y1
        filtered.append((tag_id, points))

    return [item[0] for item in filtered], [item[1] for item in filtered]


# ============================================================
# 标签区域点云
# ============================================================

def tag_roi_to_points(depth_image, tag_corners, depth_scale_m, camera_k, distortion):
    polygon = np.round(tag_corners).astype(np.int32)
    x, y, width, height = cv2.boundingRect(polygon)

    x = max(0, x)
    y = max(0, y)
    width = min(width, depth_image.shape[1] - x)
    height = min(height, depth_image.shape[0] - y)

    if width <= 0 or height <= 0:
        return np.empty((0, 3), dtype=np.float64)

    depth_roi = depth_image[y:y + height, x:x + width]
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, polygon - np.array([x, y]), 255)

    u_grid, v_grid = np.meshgrid(np.arange(x, x + width, dtype=np.float64), np.arange(y, y + height, dtype=np.float64))
    depth_m = depth_roi.astype(np.float64) * depth_scale_m
    valid = (mask > 0) & (depth_m >= MIN_DEPTH_M) & (depth_m <= MAX_DEPTH_M)

    if not np.any(valid):
        return np.empty((0, 3), dtype=np.float64)

    pixels = np.column_stack((u_grid[valid], v_grid[valid])).reshape(-1, 1, 2)
    normalized = cv2.undistortPoints(pixels, camera_k, distortion).reshape(-1, 2)
    z = depth_m[valid]
    return np.column_stack((normalized[:, 0] * z, normalized[:, 1] * z, z))


# ============================================================
# 平面拟合与对称外包框
# ============================================================

def fit_plane_and_symmetric_box(points):
    """
    对标签区域点云拟合平面，仅保留平面内点。

    中心点：
        使用平面内点的三维轴对齐外包框 AABB 中心。

    黄色框：
        仍然保留平面内的对称外包框，用于显示标签平面的范围。
    """
    if len(points) < PLANE_MIN_POINTS:
        return None

    rng = np.random.default_rng()
    best_inliers = None
    best_count = 0

    for _ in range(PLANE_NUM_ITERATIONS):
        sample = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(sample[1] - sample[0], sample[2] - sample[0])
        norm = np.linalg.norm(normal)

        if norm < 1e-10:
            continue

        normal /= norm
        distance = np.abs(points @ normal - np.dot(sample[0], normal))
        inliers = distance <= PLANE_DISTANCE_THRESHOLD_M

        count = np.count_nonzero(inliers)
        if count > best_count:
            best_inliers = inliers
            best_count = count
            if count == len(points):
                break

    if best_count < PLANE_MIN_POINTS:
        return None

    plane_points = points[best_inliers]

    # ========================================================
    # 使用 Open3D AABB 获得三维中心
    # ========================================================
    plane_pcd = o3d.geometry.PointCloud()
    plane_pcd.points = o3d.utility.Vector3dVector(plane_points)

    aabb = plane_pcd.get_axis_aligned_bounding_box()
    center = np.asarray(aabb.get_center().tolist(), dtype=np.float64)

    # ========================================================
    # 拟合平面法线
    # ========================================================
    plane_mean = plane_points.mean(axis=0)
    _, _, vh = np.linalg.svd(plane_points - plane_mean, full_matrices=False)

    axis_x = vh[0]
    normal = vh[2]

    # 法线与相机 +Z 方向相反
    if np.dot(normal, np.array([0.0, 0.0, 1.0])) > 0:
        normal = -normal

    axis_y = np.cross(normal, axis_x)
    axis_y /= np.linalg.norm(axis_y) + 1e-12

    axis_x = np.cross(axis_y, normal)
    axis_x /= np.linalg.norm(axis_x) + 1e-12

    # ========================================================
    # 计算关于 AABB 中心对称的平面外包框
    # ========================================================
    projection_x = (plane_points - center) @ axis_x
    projection_y = (plane_points - center) @ axis_y

    half_width = float(np.max(np.abs(projection_x)))
    half_height = float(np.max(np.abs(projection_y)))

    corners = np.array([
        center - half_width * axis_x - half_height * axis_y,
        center + half_width * axis_x - half_height * axis_y,
        center + half_width * axis_x + half_height * axis_y,
        center - half_width * axis_x + half_height * axis_y,
    ], dtype=np.float64)

    return {
        "center": center,
        "normal": normal,
        "box_corners": corners,
        "width": 2.0 * half_width,
        "height": 2.0 * half_height,
        "plane_point_count": len(plane_points),
        "plane_points": plane_points,
    }

# ============================================================
# 遮挡推算
# ============================================================

def estimate_rigid_transform(source_points, target_points):
    source_center = source_points.mean(axis=0)
    target_center = target_points.mean(axis=0)
    covariance = (source_points - source_center).T @ (target_points - target_center)
    u, _, vt = np.linalg.svd(covariance)
    rotation = vt.T @ u.T

    if np.linalg.det(rotation) < 0:
        vt[-1] *= -1
        rotation = vt.T @ u.T

    translation = target_center - rotation @ source_center
    return rotation, translation


def rotation_align_vectors(source_vector, target_vector):
    source_vector = source_vector / (np.linalg.norm(source_vector) + 1e-12)
    target_vector = target_vector / (np.linalg.norm(target_vector) + 1e-12)

    cross = np.cross(source_vector, target_vector)
    dot = float(np.clip(np.dot(source_vector, target_vector), -1.0, 1.0))
    cross_norm = np.linalg.norm(cross)

    if cross_norm < 1e-10:
        if dot > 0:
            return np.eye(3)

        helper = np.array([1.0, 0.0, 0.0]) if abs(source_vector[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(source_vector, helper)
        axis /= np.linalg.norm(axis) + 1e-12
        return 2.0 * np.outer(axis, axis) - np.eye(3)

    skew = np.array([
        [0.0, -cross[2], cross[1]],
        [cross[2], 0.0, -cross[0]],
        [-cross[1], cross[0], 0.0],
    ])

    return np.eye(3) + skew + skew @ skew * ((1.0 - dot) / (cross_norm ** 2))


def complete_tag_centers(measured_centers):
    """
    使用最近一次完整结果补齐遮挡标签。

    返回：
        completed_centers：补齐后的 1～4 标签中心
        sources：measured / inferred / cached
        mode：当前补齐方式
    """
    global LAST_FULL_TAG_CENTERS

    measured_centers = {tag_id: np.asarray(center, dtype=np.float64) for tag_id, center in measured_centers.items() if tag_id in EXPECTED_TAG_IDS}
    visible_ids = sorted(measured_centers.keys())

    if set(visible_ids) == EXPECTED_TAG_IDS:
        LAST_FULL_TAG_CENTERS = {tag_id: center.copy() for tag_id, center in measured_centers.items()}
        return measured_centers, {tag_id: "measured" for tag_id in visible_ids}, "full_update"

    if not LAST_FULL_TAG_CENTERS:
        return measured_centers, {tag_id: "measured" for tag_id in visible_ids}, "no_full_cache"

    if len(visible_ids) == 0:
        cached = {tag_id: center.copy() for tag_id, center in LAST_FULL_TAG_CENTERS.items()}
        return cached, {tag_id: "cached" for tag_id in cached}, "all_hidden_last_known"

    source_points = np.array([LAST_FULL_TAG_CENTERS[tag_id] for tag_id in visible_ids])
    target_points = np.array([measured_centers[tag_id] for tag_id in visible_ids])

    if len(visible_ids) >= 3:
        rotation, translation = estimate_rigid_transform(source_points, target_points)
        mode = "rigid_transform"
    elif len(visible_ids) == 2:
        rotation = rotation_align_vectors(source_points[1] - source_points[0], target_points[1] - target_points[0])
        translation = target_points.mean(axis=0) - rotation @ source_points.mean(axis=0)
        mode = "two_point_transform"
    else:
        rotation = np.eye(3)
        translation = target_points[0] - source_points[0]
        mode = "translation_only"

    completed = {}
    sources = {}

    for tag_id in sorted(EXPECTED_TAG_IDS):
        if tag_id in measured_centers:
            completed[tag_id] = measured_centers[tag_id]
            sources[tag_id] = "measured"
        else:
            completed[tag_id] = rotation @ LAST_FULL_TAG_CENTERS[tag_id] + translation
            sources[tag_id] = "inferred"

    return completed, sources, mode


def get_tag_center_pixels(detected_tags):
    """获取当前实际识别到的 4 个码的二维中心像素坐标。"""
    return {
        tag["id"]: np.asarray(tag["corners"], dtype=np.float64).mean(axis=0)
        for tag in detected_tags
    }


def build_rgb_scatter_grid(tag_center_pixels):
    """
    仅用于 RGB 图像显示，不用于后续三维定位。

    四个标签约定：
        ID 1：左上
        ID 2：右上
        ID 3：左下
        ID 4：右下

    原始布局：
        2 行 × 5 列
        每行包含两个端点和中间三个均匀插值点。

    四周扩充一圈：
        上方增加一行
        下方增加一行
        左侧增加一列
        右侧增加一列

    最终：
        4 行 × 7 列
    """
    if not EXPECTED_TAG_IDS.issubset(tag_center_pixels):
        return None

    p0 = np.asarray(tag_center_pixels[0], dtype=np.float64)
    p1 = np.asarray(tag_center_pixels[1], dtype=np.float64)
    p2 = np.asarray(tag_center_pixels[2], dtype=np.float64)
    p3 = np.asarray(tag_center_pixels[3], dtype=np.float64)

    # 原始每行 5 列，因此相邻列间距为左右端点距离的 1 / 4。
    # 左右各外扩一列，对应比例 -0.25 和 1.25。
    column_ratios = np.arange(-1, GRID_BASE_COL_COUNT + 1, dtype=np.float64) / (GRID_BASE_COL_COUNT - 1)

    # 原始两行分别对应 0 和 1。
    # 上下各外扩一行，对应 -1 和 2。
    row_ratios = np.array([-1.0, 0.0, 1.0, 2.0], dtype=np.float64)

    row_names = ["outer_top", "0_1", "2_3", "outer_bottom"]
    grid = []

    for row_index, (row_name, row_ratio) in enumerate(zip(row_names, row_ratios)):
        row_points = []

        for column_index, column_ratio in enumerate(column_ratios):
            top_point = p0 * (1.0 - column_ratio) + p1 * column_ratio
            bottom_point = p2 * (1.0 - column_ratio) + p3 * column_ratio
            point = top_point * (1.0 - row_ratio) + bottom_point * row_ratio

            logical_column = column_index - GRID_EXPAND_RING

            if row_name in ("0_1", "2_3") and 0 <= logical_column < GRID_BASE_COL_COUNT:
                label = f"{row_name}:{logical_column}"
            elif SHOW_ALL_GRID_LABELS:
                label = f"{row_name}:{logical_column}"
            else:
                label = ""

            row_points.append({
                "pixel": point,
                "label": label,
                "row": row_index,
                "column": column_index,
            })

        grid.append(row_points)

    return grid

def build_3d_scatter_grid(tag_centers):
    """
    根据 4 个 AprilTag 的三维中心，生成 4 行 × 7 列空间网格点。

    标签约定：
        ID 1：左上
        ID 2：右上
        ID 3：左下
        ID 4：右下

    返回：
        grid[row][col] = [x, y, z]
    """
    if not EXPECTED_TAG_IDS.issubset(tag_centers):
        return None

    p0 = np.asarray(tag_centers[0], dtype=np.float64)
    p1 = np.asarray(tag_centers[1], dtype=np.float64)
    p2 = np.asarray(tag_centers[2], dtype=np.float64)
    p3 = np.asarray(tag_centers[3], dtype=np.float64)

    column_ratios = np.arange(-1, GRID_BASE_COL_COUNT + 1, dtype=np.float64) / (GRID_BASE_COL_COUNT - 1)
    row_ratios = np.array([-1.0, 0.0, 1.0, 2.0], dtype=np.float64)

    grid = []

    for row_ratio in row_ratios:
        row_points = []

        for column_ratio in column_ratios:
            top_point = p0 * (1.0 - column_ratio) + p1 * column_ratio
            bottom_point = p2 * (1.0 - column_ratio) + p3 * column_ratio
            point = top_point * (1.0 - row_ratio) + bottom_point * row_ratio

            row_points.append(point)

        grid.append(row_points)

    return grid

def build_roi_3d_centers(scatter_grid_3d):
    """
    根据 4 行 × 7 列三维网格点，计算 3 行 × 6 列 ROI 中心。

    grid_index 固定定义：
        第 0 行： 0,  1,  2,  3,  4,  5
        第 1 行： 6,  7,  8,  9, 10, 11
        第 2 行：12, 13, 14, 15, 16, 17

    每个 ROI 中心：
        四角空间坐标均值
    """
    if scatter_grid_3d is None:
        return {}

    row_count = len(scatter_grid_3d) - 1
    col_count = len(scatter_grid_3d[0]) - 1
    roi_centers = {}

    for row in range(row_count):
        for col in range(col_count):
            grid_index = row * col_count + col

            corners = np.array([
                scatter_grid_3d[row][col],
                scatter_grid_3d[row][col + 1],
                scatter_grid_3d[row + 1][col + 1],
                scatter_grid_3d[row + 1][col],
            ], dtype=np.float64)

            roi_centers[grid_index] = corners.mean(axis=0)

    return roi_centers

def draw_rgb_scatter_grid(image, grid):
    """在 RGB 图像上绘制扩充后的 4 行 × 7 列散点网格。"""
    if grid is None:
        return image

    result_image = image

    # 绘制 4 条横线
    for row_points in grid:
        pixels = np.round([item["pixel"] for item in row_points]).astype(np.int32)
        cv2.polylines(result_image, [pixels], False, (255, 255, 0), 2)

    # 绘制 7 条纵线
    for column_index in range(len(grid[0])):
        pixels = np.round([row[column_index]["pixel"] for row in grid]).astype(np.int32)
        cv2.polylines(result_image, [pixels], False, (255, 255, 0), 2)

    # 绘制散点和必要标签
    for row_points in grid:
        for item in row_points:
            x, y = np.round(item["pixel"]).astype(np.int32)
            cv2.circle(result_image, (int(x), int(y)), 5, (255, 0, 255), -1)

            if item["label"]:
                cv2.putText(
                    result_image,
                    item["label"],
                    (int(x) + 6, int(y) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (255, 0, 255),
                    1,
                    cv2.LINE_AA,
                )

    return result_image

def order_quad_points(points):
    """将四边形角点整理为：左上、右上、右下、左下。"""
    points = np.asarray(points, dtype=np.float32)
    ordered = np.zeros((4, 2), dtype=np.float32)
    point_sum = points.sum(axis=1)
    point_diff = np.diff(points, axis=1).reshape(-1)

    ordered[0] = points[np.argmin(point_sum)]
    ordered[2] = points[np.argmax(point_sum)]
    ordered[1] = points[np.argmin(point_diff)]
    ordered[3] = points[np.argmax(point_diff)]
    return ordered


def warp_roi(image, quad_points):
    """将倾斜四边形 ROI 透视矫正为固定尺寸矩形。"""
    src = order_quad_points(quad_points)
    dst = np.array([
        [0, 0],
        [ROI_WARP_WIDTH - 1, 0],
        [ROI_WARP_WIDTH - 1, ROI_WARP_HEIGHT - 1],
        [0, ROI_WARP_HEIGHT - 1],
    ], dtype=np.float32)

    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image, matrix, (ROI_WARP_WIDTH, ROI_WARP_HEIGHT))

def detect_metal_part(roi_image):
    """
    判断 ROI 内是否存在偏银色、金属色零件。

    当前依据：
        1. 银灰色通常饱和度较低
        2. 亮度通常处于中高区间
        3. 金属零件具有明显边缘和灰度变化

    返回：
        occupied：0 或 1
        metrics：调试指标
    """
    height, width = roi_image.shape[:2]
    margin_x = int(width * ROI_INNER_MARGIN_RATIO)
    margin_y = int(height * ROI_INNER_MARGIN_RATIO)

    inner = roi_image[
        margin_y:height - margin_y,
        margin_x:width - margin_x,
    ]

    if inner.size == 0:
        return 0, {}

    hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)

    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    metal_mask = (
        (saturation <= METAL_MAX_SATURATION)
        &
        (value >= METAL_MIN_VALUE)
        &
        (value <= METAL_MAX_VALUE)
    )

    edges = cv2.Canny(gray, 50, 130)

    metal_ratio = float(np.mean(metal_mask))
    edge_ratio = float(np.mean(edges > 0))
    gray_std = float(np.std(gray))

    occupied = int(
        metal_ratio >= METAL_MIN_RATIO
        and edge_ratio >= METAL_MIN_EDGE_RATIO
        and gray_std >= METAL_MIN_GRAY_STD
    )

    metrics = {
        "metal_ratio": metal_ratio,
        "edge_ratio": edge_ratio,
        "gray_std": gray_std,
    }

    return occupied, metrics

def create_sphere(center, radius, color):
    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
    sphere.translate(np.asarray(center, dtype=np.float64))
    sphere.paint_uniform_color(color)
    return sphere

def extract_and_classify_grid_rois(
    rgb_scatter_grid, check_order, detections, depth_image, depth_scale_m, roi, min_depth_coverage,
):
    """Check the requested slots and return the first visible empty candidate."""
    if rgb_scatter_grid is None:
        return [], None

    centers = [get_detection_center(detection) for detection in detections]
    boxes = [
        np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
        for x1, y1, x2, y2 in (detection["bbox_xyxy"] for detection in detections)
        if x2 > x1 and y2 > y1
    ]
    left, top, right, bottom = clip_roi(roi, depth_image.shape)
    col_count = len(rgb_scatter_grid[0]) - 1
    results = []
    first_empty_roi = None

    for order_index, grid_index in enumerate(check_order):
        row, col = grid_index_to_row_col(grid_index, col_count)
        if row < 0 or row >= len(rgb_scatter_grid) - 1:
            continue
        quad = np.array([
            rgb_scatter_grid[row][col]["pixel"],
            rgb_scatter_grid[row][col + 1]["pixel"],
            rgb_scatter_grid[row + 1][col + 1]["pixel"],
            rgb_scatter_grid[row + 1][col]["pixel"],
        ], dtype=np.float32)

        state, coverage = check_slot(
            quad, centers, boxes, depth_image, depth_scale_m,
            (left, top, right, bottom), min_depth_coverage,
        )
        result = {
            "grid_index": grid_index,
            "order_index": order_index,
            "row": row,
            "col": col,
            "state": state,
            "depth_coverage": coverage,
        }
        results.append(result)
        if state == "empty_candidate" and first_empty_roi is None:
            first_empty_roi = result

    return results, first_empty_roi


def check_slot(quad, centers, boxes, depth_image, depth_scale_m, roi, min_depth_coverage):
    left, top, right, bottom = roi
    if (
        not np.isfinite(quad).all()
        or (quad < [left, top]).any()
        or (quad >= [right, bottom]).any()
        or not cv2.isContourConvex(quad)
        or cv2.contourArea(quad) < 1
    ):
        return "unverified", None

    if any(cv2.pointPolygonTest(quad, tuple(center), False) >= 0 for center in centers):
        return "occupied", None

    center = quad.mean(axis=0)
    inner = center + (quad - center) * (1 - 2 * ROI_INNER_MARGIN_RATIO)
    if any(cv2.intersectConvexConvex(inner, box)[0] > 0 for box in boxes):
        return "unverified", None

    x, y, width, height = cv2.boundingRect(inner)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.round(inner - [x, y]).astype(np.int32), 1)
    depth = depth_image[y:y + height, x:x + width] * depth_scale_m
    valid = (depth >= MIN_DEPTH_M) & (depth <= MAX_DEPTH_M) & (mask != 0)
    coverage = np.count_nonzero(valid) / np.count_nonzero(mask)
    state = "empty_candidate" if coverage >= min_depth_coverage else "unverified"
    return state, coverage


def draw_roi_status(image, rgb_scatter_grid, first_empty_roi):
    """
    只在结果图上标出“第一个空缺 ROI”。
    用红色圆圈标记，并显示 roi_顺序号。
    """
    if rgb_scatter_grid is None or first_empty_roi is None:
        return image

    result_image = image

    row = first_empty_roi["row"]
    col = first_empty_roi["col"]
    order_index = first_empty_roi["order_index"]

    corners = np.array([
        rgb_scatter_grid[row][col]["pixel"],
        rgb_scatter_grid[row][col + 1]["pixel"],
        rgb_scatter_grid[row + 1][col + 1]["pixel"],
        rgb_scatter_grid[row + 1][col]["pixel"],
    ], dtype=np.float64)

    center = np.round(corners.mean(axis=0)).astype(np.int32)

    cv2.circle(result_image, tuple(center), 18, (0, 0, 255), 3)
    cv2.putText(
        result_image,
        f"roi_{order_index}",
        (int(center[0]) + 10, int(center[1]) - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2,
        cv2.LINE_AA,
    )

    return result_image

# ============================================================
# 结果可视化
# ============================================================

def project_points(points_3d, camera_k, distortion):
    points_3d = np.asarray(points_3d, dtype=np.float64).reshape(-1, 3)
    if len(points_3d) == 0:
        return np.empty((0, 2), dtype=np.int32)

    image_points, _ = cv2.projectPoints(
        points_3d,
        np.zeros((3, 1), dtype=np.float64),
        np.zeros((3, 1), dtype=np.float64),
        camera_k,
        distortion,
    )

    return np.round(image_points.reshape(-1, 2)).astype(np.int32)


def draw_result(image, detected_tags, completed_centers, sources, rgb_scatter_grid, camera_k, distortion):
    result_image = image.copy()

    if detected_tags:
        cv2.aruco.drawDetectedMarkers(
            result_image,
            [tag["corners"].reshape(1, 4, 2).astype(np.float32) for tag in detected_tags],
            np.array([[tag["id"]] for tag in detected_tags], dtype=np.int32),
        )

    # 只绘制标签三维中心，不再绘制黄色外包框
    for tag_id, center in completed_centers.items():
        center_pixel = project_points([center], camera_k, distortion)[0]
        source = sources.get(tag_id, "unknown")

        if source == "measured":
            color = (0, 0, 255)
        elif source == "inferred":
            color = (0, 165, 255)
        else:
            color = (180, 180, 180)

        cv2.circle(result_image, tuple(center_pixel), 5, color, -1)
        cv2.putText(
            result_image,
            f"ID={tag_id}",
            (center_pixel[0] + 8, center_pixel[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA,
        )

    result_image = draw_rgb_scatter_grid(result_image, rgb_scatter_grid)
    return result_image


def visualize_tag_plane_clouds(tag_planes, roi_3d_centers, first_empty_roi):
    """
    显示：
        4 个 AprilTag 平面拟合后的点云
        18 个 ROI 空间中心
        下一个空缺 ROI 使用更大的红色球强调
    """
    if not tag_planes:
        print("[WARN] 没有可显示的标签平面点云")
        return

    tag_colors = {
        0: [1.0, 0.0, 0.0],
        1: [0.0, 1.0, 0.0],
        2: [0.0, 0.0, 1.0],
        3: [1.0, 0.0, 1.0],
    }

    geometries = [
        o3d.geometry.TriangleMesh.create_coordinate_frame(
            size=0.08,
            origin=[0.0, 0.0, 0.0],
        )
    ]

    # 4 个标签拟合后的平面点云
    for tag_id in sorted(tag_planes):
        plane_points = tag_planes[tag_id]["plane_points"]

        if len(plane_points) == 0:
            continue

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(plane_points)
        pcd.paint_uniform_color(tag_colors.get(tag_id, [0.5, 0.5, 0.5]))
        geometries.append(pcd)

        geometries.append(
            create_sphere(
                center=tag_planes[tag_id]["center"],
                radius=TAG_CENTER_RADIUS,
                color=tag_colors.get(tag_id, [0.5, 0.5, 0.5]),
            )
        )

    # 18 个 ROI 空间中心
    next_grid_index = None

    if first_empty_roi is not None:
        next_grid_index = first_empty_roi["grid_index"]

    for grid_index, center in roi_3d_centers.items():
        if grid_index == next_grid_index:
            geometries.append(
                create_sphere(
                    center=center,
                    radius=NEXT_ROI_POINT_RADIUS,
                    color=[1.0, 0.0, 0.0],
                )
            )
        else:
            geometries.append(
                create_sphere(
                    center=center,
                    radius=ROI_POINT_RADIUS,
                    color=[0.0, 1.0, 1.0],
                )
            )

    print("[INFO] Open3D：标签点云 + 18 个 ROI 空间中心")
    print("[INFO] 青色小球：普通 ROI；红色大球：下一个空缺 ROI")

    o3d.visualization.draw_geometries(
        geometries,
        window_name="AprilTag Planes and ROI Centers",
    )

# ============================================================
# 单次触发处理
# ============================================================

def run_tag_task(
    frame, detector, item_model, roi, detection_settings, check_order,
    remote_mode=False, show_cloud=False, *, min_slot_depth_coverage=0.25,
):
    color_image, depth_image, camera_k, distortion, depth_scale_m = frame
    tag_ids, tag_corners = detect_tags(color_image, detector, roi)

    detected_tags = [{"id": tag_id, "corners": corners} for tag_id, corners in zip(tag_ids, tag_corners)]
    visible_tag_ids = set(tag_ids)
    missing_tag_ids = sorted(EXPECTED_TAG_IDS - visible_tag_ids)

    ambiguous = len(tag_ids) != len(visible_tag_ids)
    if missing_tag_ids or ambiguous:
        print(f"[TAG] 标签识别不完整或存在重复：识别到 {tag_ids}，缺少 {missing_tag_ids}")
        result_image = color_image.copy()
        result_image = draw_roi_box(result_image, roi, "TAG ROI")
        if detected_tags:
            cv2.aruco.drawDetectedMarkers(result_image, [tag["corners"].reshape(1, 4, 2).astype(np.float32) for tag in detected_tags], np.array([[tag["id"]] for tag in detected_tags], dtype=np.int32))
        RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(RESULT_PATH), result_image)
        if not remote_mode:
            cv2.imshow(WINDOW_RESULT, result_image)
            cv2.waitKey(1)
        return {
            "msg": "tag_ambiguous" if ambiguous else "tag_incomplete",
            "xyz": None, "radius": None,
            "observation_code": 5 if ambiguous else 3 if visible_tag_ids else 1,
        }

    tag_planes = {}
    for tag in detected_tags:
        points = tag_roi_to_points(depth_image, tag["corners"], depth_scale_m, camera_k, distortion)
        plane = fit_plane_and_symmetric_box(points)
        if plane is None:
            print(f"[WARN] ID={tag['id']} 点云不足，无法拟合标签平面")
            continue
        tag_planes[tag["id"]] = plane

    measured_centers = {tag_id: plane["center"] for tag_id, plane in tag_planes.items()}
    missing_plane_ids = sorted(EXPECTED_TAG_IDS - set(measured_centers.keys()))

    if missing_plane_ids:
        print(f"[TAG ERROR] 标签深度平面拟合不完整：失败 ID={missing_plane_ids}")
        return {"msg": "tag_plane_incomplete", "xyz": None, "radius": None}

    completed_centers, sources, mode = complete_tag_centers(measured_centers)
    scatter_grid_3d = build_3d_scatter_grid(completed_centers)
    roi_3d_centers = build_roi_3d_centers(scatter_grid_3d)

    tag_center_pixels = get_tag_center_pixels(detected_tags)
    rgb_scatter_grid = build_rgb_scatter_grid(tag_center_pixels)

    item_detections = detect_objects_in_roi(model=item_model, image=color_image, roi=roi, **detection_settings)
    slot_results, first_empty_roi = extract_and_classify_grid_rois(
        rgb_scatter_grid, check_order, item_detections, depth_image,
        depth_scale_m, roi, min_slot_depth_coverage,
    )

    result_image = draw_result(color_image, detected_tags, completed_centers, sources, rgb_scatter_grid, camera_k, distortion)
    result_image = draw_detections(result_image, item_detections, item_model.names)
    result_image = draw_roi_box(result_image, roi, "DETECT ROI")

    result_image = draw_roi_order_labels(image=result_image, rgb_scatter_grid=rgb_scatter_grid, check_order=check_order)
    result_image = draw_roi_status(image=result_image, rgb_scatter_grid=rgb_scatter_grid, first_empty_roi=first_empty_roi)
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if cv2.imwrite(str(RESULT_PATH), result_image):
        print(f"[SAVE] 结果已保存：{RESULT_PATH}")
    else:
        print(f"[WARN] 保存失败：{RESULT_PATH}")

    if not remote_mode:
        cv2.imshow(WINDOW_RESULT, result_image)
        cv2.waitKey(1)

    print("=" * 70)
    print(f"[RESULT] 图像识别到标签：{sorted(tag_ids)}")
    print(f"[RESULT] 成功恢复三维中心：{sorted(measured_centers.keys())}")
    print(f"[RESULT] 补齐模式：{mode}")

    for tag_id in sorted(completed_centers):
        center = completed_centers[tag_id]
        print(f"[TAG {tag_id}] source={sources[tag_id]:<8} center=[{center[0]:.6f}, {center[1]:.6f}, {center[2]:.6f}] m")

    print("[ROI_3D_CENTERS] 固定 grid_index 顺序：")
    for grid_index in sorted(roi_3d_centers):
        center = roi_3d_centers[grid_index]
        print(f"  grid_{grid_index:02d}: [{center[0]:.6f}, {center[1]:.6f}, {center[2]:.6f}] m")

    print("[ROI_OCCUPANCY]")
    print(f"  检查顺序 CHECK_ORDER = {check_order}")
    print(f"  已检查结果：{[slot['state'] for slot in slot_results]}")

    if first_empty_roi is None:
        print("[RETURN] 未发现空缺位置")
        unverified = not slot_results or any(slot["state"] == "unverified" for slot in slot_results)
        all_occupied = len(slot_results) == GRID_ROWS * GRID_COLS and not unverified
        return {
            "msg": "slot_unverified" if unverified else "no_empty_roi",
            "xyz": None, "radius": None,
            "observation_code": 8 if all_occupied else 3,
        }

    grid_index = first_empty_roi["grid_index"]
    order_index = first_empty_roi["order_index"]
    center = roi_3d_centers.get(grid_index)

    if center is None or not np.isfinite(center).all() or center[2] <= 0:
        print(f"[WARN] grid_index={grid_index} 没有有效的三维坐标")
        return {"msg": "tag_grid_center_missing", "xyz": None, "radius": None}

    print(f"[NEXT_EMPTY] roi_{order_index} | grid_index={grid_index} | center=[{center[0]:.6f}, {center[1]:.6f}, {center[2]:.6f}] m")

    if show_cloud and not remote_mode:
        visualize_tag_plane_clouds(tag_planes=tag_planes, roi_3d_centers=roi_3d_centers, first_empty_roi=first_empty_roi)

    return {
        "msg": "ok",
        "xyz": [float(value) for value in center],
        "radius": None,
        "slot_id": grid_index,
        "quality": {"depth_coverage": first_empty_roi["depth_coverage"]},
    }


def tag_detect():
    config = load_config()
    camera_config = config["camera"]
    profile = camera_config["profiles"][camera_config["active"]]
    display = config["display"]
    remote_mode = is_remote_mode(display["remote_mode"])

    detector = create_detector()
    item_model = load_item_model(config=config)
    print("[INFO] 空格或 Enter：识别当前帧")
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
                    return None
                if key in (" ", "\r", "\n"):
                    return run_tag_task(
                        frame, detector, item_model, profile["tag_roi"],
                        config["detection"], config["tag"]["check_order"],
                        remote_mode=remote_mode, show_cloud=display["show_point_cloud"],
                        min_slot_depth_coverage=config["tag"]["min_slot_depth_coverage"],
                    )
    finally:
        if not remote_mode:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    result = tag_detect()
    print(f"[FINAL_RESULT] {result}")
