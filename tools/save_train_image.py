# -*- coding: utf-8 -*-
# 交互式采集训练用彩色图片
# 使用配置选定的相机开启彩色流。窗口提示下一张图的文件名，空格保存 PNG，q 或 Esc 退出。
# 图片写入当前工作目录下的 data/。保存原始 BGR 彩色画面，窗口文字仅用于提示。
# START_FROM_ZERO 决定从 0 开始还是接着已有编号保存。从 0 开始可能覆盖同名图片。

import sys
from pathlib import Path

import cv2

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.camera import RGBDCamera
from utils.config import load_config


SAVE_DIR = Path("./data")

WINDOW_NAME = "Color Viewer"

# 是否从 0 开始保存
# True：每次运行都从 0.png 开始，可能覆盖旧图片
# False：自动从已有最大编号后继续
START_FROM_ZERO = True


def get_start_index(save_dir: Path) -> int:
    """
    获取保存起始编号。
    START_FROM_ZERO=True 时，从 0 开始。
    START_FROM_ZERO=False 时，从已有最大编号 + 1 开始。
    """
    if START_FROM_ZERO:
        return 0

    max_idx = -1
    for file in save_dir.glob("*.png"):
        try:
            idx = int(file.stem)
            max_idx = max(max_idx, idx)
        except ValueError:
            pass

    return max_idx + 1


def main():
    camera_config = load_config()["camera"]
    try:
        with RGBDCamera(camera_config, enable_depth=False) as camera:
            SAVE_DIR.mkdir(parents=True, exist_ok=True)
            save_idx = get_start_index(SAVE_DIR)

            print(f"[INFO] {camera.name} color stream started.")
            print("[INFO] Press SPACE to save image.")
            print("[INFO] Press q or ESC to exit.")
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

            while True:
                capture = camera.read()
                if capture is None:
                    continue
                color_image = capture.color

                show_image = color_image.copy()

                cv2.putText(
                    show_image,
                    f"Next save: {save_idx}.png | SPACE: save | q/ESC: exit",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA
                )

                cv2.imshow(WINDOW_NAME, show_image)

                key = cv2.waitKey(1) & 0xFF

                if key == 32:  # 空格键
                    save_path = SAVE_DIR / f"{save_idx}.png"
                    ok = cv2.imwrite(str(save_path), color_image)

                    if ok:
                        print(f"[SAVE] {save_path}")
                        save_idx += 1
                    else:
                        print(f"[ERROR] Save failed: {save_path}")

                elif key == ord("q") or key == 27:  # q 或 ESC
                    print("[INFO] Exit.")
                    break

    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()


# labelimg E:\code\conveyor_picking\tools\data\train E:\code\conveyor_picking\tools\data\train/labels/classes.txt E:\code\conveyor_picking\tools\data\labels