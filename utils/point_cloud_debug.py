# 单次活塞观测的点云导出
# 保存首选活塞的 RANSAC 输入点、平面内点和源帧信息，三维坐标使用相机坐标系与米制单位。
# 先写完整的临时目录，再发布到 debug/point_clouds，查看器可以直接打开该目录。

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import open3d as o3d

from utils.config import PROJECT_ROOT


POINT_CLOUD_DIR = PROJECT_ROOT / "debug" / "point_clouds"
CLOUD_FILES = {"input": "input.ply", "inliers": "plane_inliers.ply"}
METADATA_FILE = "metadata.json"


def save_selected_piston_clouds(run_id, frame_seq, target_id, candidate):
    """Write the exact two point clouds used for the selected observation."""
    raw, inliers = candidate["plane_clouds"]
    directory = POINT_CLOUD_DIR / f"{run_id}-frame-{frame_seq}"
    metadata = {
        "task_code": 101,
        "task_run_id": run_id,
        "frame_seq": frame_seq,
        "target_id": target_id,
        "frame_id": "camera",
        "unit": "m",
        "bbox_xyxy": candidate["candidate"]["bbox_xyxy"],
        "center_camera_m": candidate["xyz"],
        "radius_m": candidate["radius"],
        "input_points": len(raw.points),
        "inlier_points": len(inliers.points),
    }

    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".cloud-", dir=directory.parent) as staging:
        bundle = Path(staging) / "bundle"
        bundle.mkdir()
        for layer, cloud in (("input", raw), ("inliers", inliers)):
            path = bundle / CLOUD_FILES[layer]
            if not o3d.io.write_point_cloud(str(path), cloud):
                raise OSError(f"无法保存点云 {path.name}")
        (bundle / METADATA_FILE).write_text(
            json.dumps(metadata, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
            encoding="utf-8",
        )
        bundle.rename(directory)
    return directory
