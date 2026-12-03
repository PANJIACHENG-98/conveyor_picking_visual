# 手眼外参与三维坐标变换
# 从当前相机配置读取 T_head_camera，校验矩阵尺寸、齐次矩阵末行和旋转部分。
# 外参方向为相机坐标系到机器人头部末端坐标系。配置中 4×4 矩阵的平移单位为米。
# 现有变换接口内部用毫米做矩阵乘法，加载时转换平移。camera_xyz_to_end_xyz 接收并返回以米为单位的三维点。
# 坐标转换作用于位置，半径等长度量仍以米表示。

import numpy as np


def load_hand_eye_transform_mm(camera_config):
    """Convert the selected profile's meter-based transform for legacy geometry."""
    active = camera_config["active"]
    value = camera_config["profiles"][active]["T_head_camera"]
    if value is None:
        return None
    matrix = validate_rigid_transform(value, f"camera.profiles.{active}.T_head_camera")
    matrix[:3, 3] *= 1000.0
    return matrix


def validate_rigid_transform(matrix, source):
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (4, 4):
        raise ValueError(f"手眼标定矩阵必须为 4×4：{source}，当前 shape={matrix.shape}")

    rotation = matrix[:3, :3]
    if not (
        np.isfinite(matrix).all()
        and np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-6)
        and np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3)
        and np.isclose(np.linalg.det(rotation), 1.0, atol=1e-3)
    ):
        raise ValueError(f"手眼标定矩阵 M 必须为有效的刚体变换：{source}")
    return matrix


def camera_xyz_to_end_xyz(xyz_camera_m, rt_cam_to_end):
    """
    将相机坐标系下的单个三维点转换到机器人末端坐标系。

    参数：
        xyz_camera_m：
            相机坐标系下的 [x, y, z]，单位 m。

        rt_cam_to_end：
            相机到末端的 4×4 齐次矩阵。
            其中平移单位为 mm。

    返回：
        末端坐标系下的 [x, y, z]，单位 m。
    """
    if xyz_camera_m is None:
        return None

    if len(xyz_camera_m) != 3:
        raise ValueError(
            "xyz_camera_m 必须包含 3 个元素，"
            f"实际收到：{xyz_camera_m}"
        )

    point_camera_mm = np.array(
        [
            float(xyz_camera_m[0]) * 1000.0,
            float(xyz_camera_m[1]) * 1000.0,
            float(xyz_camera_m[2]) * 1000.0,
            1.0,
        ],
        dtype=np.float64,
    )

    point_end_mm = rt_cam_to_end @ point_camera_mm

    return [
        float(point_end_mm[0] / 1000.0),
        float(point_end_mm[1] / 1000.0),
        float(point_end_mm[2] / 1000.0),
    ]


def convert_task_result_to_end(task_result, rt_cam_to_end):
    """
    将任务返回的相机坐标系结果统一转换到末端坐标系。

    xyz：
        camera frame → end frame

    radius：
        刚体变换前后不变，直接透传。
        单位保持为 m。
    """
    if not isinstance(task_result, dict):
        return {
            "msg": "internal_error",
            "xyz": None,
            "radius": None,
        }

    msg = str(
        task_result.get(
            "msg",
            "internal_error",
        )
    )

    xyz_camera = task_result.get("xyz")
    radius = task_result.get("radius")

    if msg != "ok" or xyz_camera is None:
        return {
            "msg": msg,
            "xyz": None,
            "radius": None,
        }

    xyz_end = camera_xyz_to_end_xyz(
        xyz_camera_m=xyz_camera,
        rt_cam_to_end=rt_cam_to_end,
    )

    print(
        "[TRANSFORM] camera xyz："
        f"[{xyz_camera[0]:.6f}, "
        f"{xyz_camera[1]:.6f}, "
        f"{xyz_camera[2]:.6f}] m"
    )

    print(
        "[TRANSFORM] end xyz："
        f"[{xyz_end[0]:.6f}, "
        f"{xyz_end[1]:.6f}, "
        f"{xyz_end[2]:.6f}] m"
    )

    if radius is not None:
        print(
            "[TRANSFORM] radius："
            f"{float(radius):.6f} m"
        )

    return {
        "msg": "ok",
        "xyz": xyz_end,
        "radius": None if radius is None else float(radius),
    }
