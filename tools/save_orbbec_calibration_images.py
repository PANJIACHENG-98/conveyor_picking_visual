# coding:utf-8
"""Capture calibration images for the camera selected in config.json."""

import os
import re
import sys
from pathlib import Path

import cv2

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.camera import RGBDCamera
from utils.config import load_config


# ============================================================
# 配置参数
# ============================================================

DATA_DIR = Path(__file__).resolve().parent / "data"
IMAGE_NAME = "saved_rgb_image.jpg"
WINDOW_NAME = "Calibration RGB"


def get_next_folder_id(base_dir: str) -> int:
    """
    扫描 base_dir 下的子文件夹。

    只统计名称为纯数字的文件夹，例如：
        data/realsense_calibration/0
        data/realsense_calibration/1
        data/realsense_calibration/2

    返回最大编号 + 1。
    如果不存在数字文件夹，则从 0 开始。
    """
    ids = []

    for name in os.listdir(base_dir):
        full_path = os.path.join(base_dir, name)

        if os.path.isdir(full_path) and re.fullmatch(r"\d+", name):
            ids.append(int(name))

    return max(ids) + 1 if ids else 0


# ============================================================
# 主程序
# ============================================================

def main():
    camera_config = load_config()["camera"]
    base_dir = DATA_DIR / f"{camera_config['active']}_calibration"
    base_dir.mkdir(parents=True, exist_ok=True)
    folder_id = get_next_folder_id(base_dir)

    print(f"[INFO] Start folder id = {folder_id}")
    print("[INFO] Press SPACE to save image.")
    print("[INFO] Press q or ESC to exit.")

    intrinsics_path = base_dir / "camera_intrinsics.yaml"
    try:
        with RGBDCamera(camera_config, enable_depth=False) as camera:
            wrote_intrinsics = False
            while True:
                capture = camera.read()
                if capture is None:
                    continue
                color_image = capture.color

                if not wrote_intrinsics:
                    camera_k, distortion = camera.factory_rgb_intrinsics()
                    storage = cv2.FileStorage(str(intrinsics_path), cv2.FILE_STORAGE_WRITE)
                    if not storage.isOpened():
                        raise RuntimeError(f"无法保存相机内参：{intrinsics_path}")
                    try:
                        storage.write("cam_K", camera_k)
                        storage.write("cam_kc", distortion)
                    finally:
                        storage.release()
                    wrote_intrinsics = True
                    print(f"[SAVE] {intrinsics_path}")

                cv2.imshow(WINDOW_NAME, color_image)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key != 32:
                    continue

                folder_path = base_dir / str(folder_id)
                folder_path.mkdir()
                save_path = folder_path / IMAGE_NAME
                if cv2.imwrite(str(save_path), color_image):
                    print(f"[SAVE] {save_path}")
                    folder_id += 1
                else:
                    print(f"[ERROR] Failed to save: {save_path}")
                    folder_path.rmdir()
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()