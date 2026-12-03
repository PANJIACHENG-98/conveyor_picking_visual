# coding: utf-8
# 训练图片的 YOLOE 批量预标注
# 从 data/train 读取图片，在第一张参考图上用鼠标框选一个目标，作为 YOLOE 的视觉提示。
# 对文件夹中的图片推理，默认把检测目标标为类别 0，并把检测框转换为归一化的 YOLO 坐标。
# 标签 TXT 与图片同目录，标注可通过 LabelImg 检查和修正。可视化和 detections.json 写入 data/yoloe_results。

import json
import re
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLOE
from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor


# ============================================================
# 配置
# ============================================================

# 图片与 LabelImg 标签存放目录
IMAGE_DIR = Path("data/train")

# 可视化推理结果与 JSON 报告存放目录
OUTPUT_DIR = Path("data/yoloe_results")

# YOLOE Visual Prompt 模型
MODEL_PATH = "yoloe-26s-seg.pt"

# 当前只有一个类别，对应 YOLO 类别编号 0
CLASS_NAME = "target"
CLASS_ID = 0

# 置信度较低是为了提高预标注召回率
# 后续需要使用 LabelImg 人工修正误检和漏检
CONF_THRESHOLD = 0.01

# 没有检测到目标时，是否生成空 txt
# True：便于在 LabelImg 中逐张检查
# False：严格按照 YOLO 规则，不生成空标签文件
SAVE_EMPTY_LABELS = True

IMAGE_SUFFIXES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}

WINDOW_SELECT = "Draw Reference Box"
WINDOW_RESULT = "YOLOE Visual Prompt Results"


# ============================================================
# 工具函数
# ============================================================

def natural_sort_key(path: Path):
    """
    自然排序：
        2.png 排在 10.png 前面。
    """
    return [
        int(text) if text.isdigit() else text.lower()
        for text in re.split(r"(\d+)", path.name)
    ]


def get_image_paths(folder: Path):
    """
    获取文件夹中的全部图片。
    """
    if not folder.exists():
        raise FileNotFoundError(f"图片文件夹不存在：{folder}")

    paths = [
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    ]

    paths.sort(key=natural_sort_key)

    if not paths:
        raise RuntimeError(f"文件夹中没有图片：{folder}")

    return paths


def read_image(path: Path):
    """
    兼容 Windows 中文路径。
    """
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)

    if image is None:
        raise RuntimeError(f"图片读取失败：{path}")

    return image


def write_image(path: Path, image: np.ndarray):
    """
    兼容 Windows 中文路径。
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    suffix = path.suffix.lower()

    if suffix not in {".jpg", ".jpeg", ".png", ".bmp"}:
        suffix = ".jpg"
        path = path.with_suffix(suffix)

    ok, encoded = cv2.imencode(suffix, image)

    if not ok:
        raise RuntimeError(f"图片编码失败：{path}")

    encoded.tofile(str(path))


def save_classes_file():
    """
    保存 LabelImg YOLO 模式需要的类别列表。

    classes.txt 中每行一个类别名称。
    行号即 YOLO 类别编号。
    """
    classes_path = IMAGE_DIR / "classes.txt"

    with open(classes_path, "w", encoding="utf-8") as file:
        file.write(CLASS_NAME + "\n")

    print(f"[SAVE] 类别文件：{classes_path}")


def save_yolo_label(image_path: Path, image: np.ndarray, detections: list):
    """
    保存 LabelImg 和 Ultralytics YOLO 均可读取的检测标签。

    每行格式：
        class_id center_x center_y width height

    后四个值均归一化到 0～1。
    """
    image_height, image_width = image.shape[:2]
    label_path = image_path.with_suffix(".txt")

    lines = []

    for detection in detections:
        x1, y1, x2, y2 = detection["bbox_xyxy"]

        # 限制检测框不超出图片范围
        x1 = max(0.0, min(float(x1), image_width - 1.0))
        y1 = max(0.0, min(float(y1), image_height - 1.0))
        x2 = max(0.0, min(float(x2), float(image_width)))
        y2 = max(0.0, min(float(y2), float(image_height)))

        box_width = x2 - x1
        box_height = y2 - y1

        if box_width <= 1.0 or box_height <= 1.0:
            continue

        center_x = ((x1 + x2) / 2.0) / image_width
        center_y = ((y1 + y2) / 2.0) / image_height
        norm_width = box_width / image_width
        norm_height = box_height / image_height

        lines.append(
            f"{CLASS_ID} "
            f"{center_x:.6f} "
            f"{center_y:.6f} "
            f"{norm_width:.6f} "
            f"{norm_height:.6f}"
        )

    if lines or SAVE_EMPTY_LABELS:
        with open(label_path, "w", encoding="utf-8") as file:
            file.write("\n".join(lines))

    return label_path


def select_reference_box(image: np.ndarray):
    """
    在第一张图片中手动画一个矩形框。

    操作：
        鼠标拖动：框选目标
        Enter / Space：确认
        c：重新框选
        Esc：取消
    """
    show_image = image.copy()

    cv2.putText(
        show_image,
        "Draw one target box, then press ENTER or SPACE",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    x, y, w, h = cv2.selectROI(
        WINDOW_SELECT,
        show_image,
        showCrosshair=True,
        fromCenter=False,
    )

    cv2.destroyWindow(WINDOW_SELECT)

    if w <= 0 or h <= 0:
        raise RuntimeError("没有选择有效矩形框")

    return [
        float(x),
        float(y),
        float(x + w),
        float(y + h),
    ]


def draw_boxes(image: np.ndarray, result):
    """
    绘制检测框，不显示分割 mask。
    """
    vis = image.copy()
    detections = []

    if result.boxes is None or len(result.boxes) == 0:
        return vis, detections

    boxes = result.boxes.xyxy.cpu().numpy()
    scores = result.boxes.conf.cpu().numpy()

    for box, score in zip(boxes, scores):
        x1, y1, x2, y2 = box

        x1_i = int(round(x1))
        y1_i = int(round(y1))
        x2_i = int(round(x2))
        y2_i = int(round(y2))

        cv2.rectangle(
            vis,
            (x1_i, y1_i),
            (x2_i, y2_i),
            (0, 0, 255),
            2,
        )

        cv2.putText(
            vis,
            f"{CLASS_NAME} {score:.3f}",
            (x1_i, max(25, y1_i - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

        detections.append(
            {
                "class_id": CLASS_ID,
                "class_name": CLASS_NAME,
                "bbox_xyxy": [
                    float(x1),
                    float(y1),
                    float(x2),
                    float(y2),
                ],
                "confidence": float(score),
            }
        )

    return vis, detections


# ============================================================
# 主函数
# ============================================================

def main():
    image_paths = get_image_paths(IMAGE_DIR)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    save_classes_file()

    reference_path = image_paths[0]
    reference_image = read_image(reference_path)

    print("=" * 70)
    print(f"[INFO] 图片数量：{len(image_paths)}")
    print(f"[INFO] 参考图片：{reference_path}")
    print("[INFO] 请在第一张图中，用鼠标框选一个目标")
    print("=" * 70)

    reference_box = select_reference_box(reference_image)

    print(f"[INFO] 参考框 xyxy：{reference_box}")

    visual_prompts = {
        "bboxes": np.array(
            [reference_box],
            dtype=np.float32,
        ),
        "cls": np.array(
            [CLASS_ID],
            dtype=np.int32,
        ),
    }

    print("[INFO] 正在加载 YOLOE 模型……")

    model = YOLOE(MODEL_PATH)

    print("[INFO] 正在提取视觉提示特征……")

    first_result = model.predict(
        source=str(reference_path),
        refer_image=str(reference_path),
        visual_prompts=visual_prompts,
        predictor=YOLOEVPSegPredictor,
        conf=CONF_THRESHOLD,
        verbose=False,
    )[0]

    all_results = []

    print("=" * 70)
    print("[INFO] 开始推理文件夹图片")
    print("[INFO] 任意键：显示下一张")
    print("[INFO] q / ESC：退出显示")
    print("=" * 70)

    for index, image_path in enumerate(image_paths):
        image = read_image(image_path)

        if index == 0:
            result = first_result
        else:
            result = model.predict(
                source=str(image_path),
                conf=CONF_THRESHOLD,
                verbose=False,
            )[0]

        vis, detections = draw_boxes(image, result)

        label_path = save_yolo_label(
            image_path=image_path,
            image=image,
            detections=detections,
        )

        cv2.putText(
            vis,
            f"{index + 1}/{len(image_paths)} | "
            f"{image_path.name} | "
            f"count={len(detections)}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

        output_image_path = OUTPUT_DIR / image_path.name

        write_image(
            output_image_path,
            vis,
        )

        item = {
            "image": image_path.name,
            "label": label_path.name,
            "detections": detections,
        }

        all_results.append(item)

        print("-" * 70)
        print(f"[IMAGE] {image_path.name}")
        print(f"[COUNT] {len(detections)}")
        print(f"[LABEL] {label_path}")

        for detection_index, detection in enumerate(detections):
            print(
                f"  [{detection_index:02d}] "
                f"bbox={detection['bbox_xyxy']} "
                f"conf={detection['confidence']:.4f}"
            )

        cv2.imshow(
            WINDOW_RESULT,
            vis,
        )

        key = cv2.waitKey(0) & 0xFF

        if key == 27 or key == ord("q"):
            print("[INFO] 用户提前结束显示")
            break

    cv2.destroyAllWindows()

    json_path = OUTPUT_DIR / "detections.json"

    with open(
        json_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            {
                "reference_image": reference_path.name,
                "reference_box_xyxy": reference_box,
                "class_id": CLASS_ID,
                "class_name": CLASS_NAME,
                "confidence_threshold": CONF_THRESHOLD,
                "results": all_results,
            },
            file,
            ensure_ascii=False,
            indent=2,
        )

    print("=" * 70)
    print("[INFO] 推理完成")
    print(f"[SAVE] LabelImg 标签目录：{IMAGE_DIR}")
    print(f"[SAVE] 类别文件：{IMAGE_DIR / 'classes.txt'}")
    print(f"[SAVE] 可视化结果：{OUTPUT_DIR}")
    print(f"[SAVE] 检测框 JSON：{json_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()