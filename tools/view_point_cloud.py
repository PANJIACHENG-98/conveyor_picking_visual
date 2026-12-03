# 查看已保存的活塞点云
# 默认读取最近一次 101 导出，支持打开指定导出目录或 PLY 文件。
# 桌面环境使用 Open3D 旋转和缩放。通过 SSH 时可用 --stats 查看点数和坐标范围。

import argparse
import json
from pathlib import Path

import open3d as o3d
import numpy as np

from utils.point_cloud_debug import CLOUD_FILES, METADATA_FILE, POINT_CLOUD_DIR


def load_cloud(source, layer):
    if source is None:
        latest = max(POINT_CLOUD_DIR.glob(f"*/{METADATA_FILE}"),
                     key=lambda path: path.stat().st_mtime_ns, default=None)
        if latest is None:
            raise ValueError("没有已保存的 101 点云，请先使用 --save-point-cloud 发起一次检测")
        source = latest.parent

    metadata = None
    if source.is_dir():
        manifest = source / METADATA_FILE
        if manifest.is_file():
            metadata = json.loads(manifest.read_text(encoding="utf-8"))
        source = source / CLOUD_FILES[layer]
    if not source.is_file():
        raise ValueError(f"找不到点云文件 {source}")

    cloud = o3d.io.read_point_cloud(str(source))
    if cloud.is_empty():
        raise ValueError(f"点云为空或读取失败 {source}")
    return source, cloud, metadata


def color_cloud(path, cloud, layer):
    orange, cyan = [1.0, 0.60, 0.12], [0.20, 0.95, 1.0]
    cloud.paint_uniform_color(cyan if path.name.lower() == CLOUD_FILES["inliers"] else orange)
    if layer == "both":
        _, inliers, _ = load_cloud(path.parent, "inliers")
        # Both PLY files store the same coordinates for each inlier.
        plane_points = set(map(tuple, np.asarray(inliers.points)))
        mask = np.fromiter((tuple(point) in plane_points for point in cloud.points),
                           dtype=bool, count=len(cloud.points))
        np.asarray(cloud.colors)[mask] = cyan


def show_cloud(path, cloud):
    viewer = o3d.visualization.Visualizer()
    if not viewer.create_window(window_name=f"Point cloud - {path.name}"):
        raise RuntimeError("无法打开 Open3D 窗口，可用 --stats 或复制点云到有桌面的电脑查看")
    try:
        viewer.add_geometry(cloud)
        options = viewer.get_render_option()
        options.background_color = np.array([0.06, 0.08, 0.11])
        options.point_size = 5
        viewer.run()
    finally:
        viewer.destroy_window()


def main():
    parser = argparse.ArgumentParser(description="查看任务 101 保存的活塞点云。")
    parser.add_argument("source", nargs="?", type=Path, help="导出目录或 PLY 文件，默认取最近一次导出")
    parser.add_argument("--layer", choices=("both", "input", "inliers"),
                        help="目录默认同时显示两类点。也可只看 input 或 inliers")
    parser.add_argument("--stats", action="store_true", help="输出元数据和坐标范围，无需打开窗口")
    args = parser.parse_args()
    try:
        layer = args.layer or ("input" if args.source and args.source.is_file() else "both")
        source, cloud, metadata = load_cloud(args.source, "input" if layer == "both" else layer)
        print(f"[POINT CLOUD] {source}")
        if metadata is not None:
            print(json.dumps(metadata, ensure_ascii=False, indent=2))
        print(f"[POINTS] {len(cloud.points)}")
        print(f"[BOUNDS] min={cloud.get_min_bound()} max={cloud.get_max_bound()}")
        if not args.stats:
            color_cloud(source, cloud, layer)
            show_cloud(source, cloud)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"[ERROR] {exc}\n")


if __name__ == "__main__":
    main()
