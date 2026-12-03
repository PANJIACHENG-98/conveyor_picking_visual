# 离线棋盘格内参标定
# 默认从 data/temp/ 下各编号目录读取 saved_rgb_image.jpg。先核对棋盘格内角点数量和方格边长。
# 使用 OpenCV 提取亚像素角点，仅采用分辨率一致且角点检测成功的图像求解内参和畸变系数。
# 运行 python tools/1_camera_calibrate.py 后，内参写入 calibration.yaml 的 cam_K 和 cam_kc。
# corner_vis 保存角点示意图，reprojection_report.txt 用像素记录总体及逐张重投影误差。

import cv2
import numpy as np
import os

# 这里一定写“内角点数”，不是格子数
chess_board_x_num = 11   # 棋盘格内角点列数
chess_board_y_num = 8    # 棋盘格内角点行数
chess_board_len = 20     # 单位：mm


def saveCameraInnerParams(filename, camera_K, camera_kc):
    outfile = cv2.FileStorage(filename, cv2.FILE_STORAGE_WRITE)
    outfile.write('cam_K', camera_K)
    outfile.write('cam_kc', camera_kc)
    outfile.release()
    print(f'相机内参已成功保存到 {filename}')


def calc_reproj_error_per_image(obj_points, img_points, rvecs, tvecs, mtx, dist):
    """
    逐张计算重投影误差
    返回:
        error_list: [
            {
                'folder': '0',
                'mean_error': ...,
                'max_error': ...,
                'num_points': ...
            },
            ...
        ]
    """
    error_list = []

    for i in range(len(obj_points)):
        projected_points, _ = cv2.projectPoints(
            obj_points[i], rvecs[i], tvecs[i], mtx, dist
        )

        projected_points = projected_points.reshape(-1, 2)
        gt_points = img_points[i].reshape(-1, 2)

        per_point_error = np.linalg.norm(gt_points - projected_points, axis=1)
        mean_error = float(np.mean(per_point_error))
        max_error = float(np.max(per_point_error))

        error_list.append({
            "mean_error": mean_error,
            "max_error": max_error,
            "num_points": len(per_point_error)
        })

    return error_list


def evaluate_error_level(mean_error):
    """
    根据单张平均重投影误差给出简单评价
    """
    if mean_error < 0.3:
        return "很好"
    elif mean_error < 0.6:
        return "较好"
    elif mean_error < 1.0:
        return "一般"
    elif mean_error < 1.5:
        return "偏差较大"
    else:
        return "明显异常"


def CalibCameraInnerParams(folder_path, camera_inner_param_path, notused):
    folders_t = os.listdir(folder_path)
    folders_t.sort()

    folders = []
    t = 0
    for folder in folders_t:
        path = os.path.join(folder_path, folder)
        if os.path.isfile(path):
            continue
        if folder == "corner_vis":
            continue
        if t in notused:
            t += 1
            continue
        folders.append(folder)
        t += 1

    obj_points = []
    img_points = []
    valid_folder_names = []

    # 保存角点绘制图
    corner_vis_dir = os.path.join(folder_path, "corner_vis")
    os.makedirs(corner_vis_dir, exist_ok=True)

    # 生成棋盘格世界坐标（单位 mm）
    objp = np.zeros((chess_board_x_num * chess_board_y_num, 3), np.float32)
    objp[:, :2] = np.mgrid[0:chess_board_x_num, 0:chess_board_y_num].T.reshape(-1, 2)
    objp *= chess_board_len

    image_size = None
    valid_count = 0

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 30, 0.001)

    print("=" * 60)
    print("开始检测棋盘格角点")
    print("=" * 60)

    for folder in folders:
        img_path = os.path.join(folder_path, folder, 'saved_rgb_image.jpg')
        img = cv2.imread(img_path)

        if img is None:
            print(f"[WARN] 图片读取失败: {img_path}")
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        if image_size is None:
            image_size = gray.shape[::-1]
        else:
            if gray.shape[::-1] != image_size:
                print(f"[WARN] 图像尺寸不一致，跳过: {img_path}")
                continue

        ret, corners = cv2.findChessboardCorners(gray, (chess_board_x_num, chess_board_y_num), None)

        if not ret:
            print(f"[WARN] 棋盘格检测失败: 文件夹 {folder} -> {img_path}")

            # 失败图也保存一份，便于排查
            fail_save_path = os.path.join(corner_vis_dir, f"{folder}_FAILED.jpg")
            cv2.imwrite(fail_save_path, img)
            continue

        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

        draw_img = img.copy()
        cv2.drawChessboardCorners(draw_img, (chess_board_x_num, chess_board_y_num), corners, True)

        # 在图上写文件夹名
        cv2.putText(
            draw_img,
            f"folder: {folder}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 255),
            2
        )

        save_vis_path = os.path.join(corner_vis_dir, f"{folder}_corners.jpg")
        cv2.imwrite(save_vis_path, draw_img)

        obj_points.append(objp.copy())
        img_points.append(corners)
        valid_folder_names.append(folder)
        valid_count += 1

        print(f"[INFO] 有效图像: 文件夹 {folder} -> {img_path}")
        print(f"       角点图已保存: {save_vis_path}")

    if valid_count < 8:
        print(f"[ERROR] 有效图像数量不足，当前只有 {valid_count} 张，建议至少 10~15 张")
        return None, None

    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
        obj_points, img_points, image_size, None, None
    )

    print("\n" + "=" * 60)
    print("整体标定结果")
    print("=" * 60)
    print("RMS 重投影误差:", ret)
    print("内参矩阵:\n", mtx)
    print("畸变系数:\n", dist)
    print("有效图像数量:", valid_count)
    print("=" * 60)

    # 逐张误差统计
    error_list = calc_reproj_error_per_image(obj_points, img_points, rvecs, tvecs, mtx, dist)

    # 绑定 folder 名
    for i in range(len(error_list)):
        error_list[i]["folder"] = valid_folder_names[i]

    # 按平均误差从大到小排序
    error_list_sorted = sorted(error_list, key=lambda x: x["mean_error"], reverse=True)

    print("\n" + "=" * 60)
    print("逐张图像重投影误差（按平均误差从大到小排序）")
    print("=" * 60)

    for idx, item in enumerate(error_list_sorted):
        folder = item["folder"]
        mean_error = item["mean_error"]
        max_error = item["max_error"]
        level = evaluate_error_level(mean_error)

        print(
            f"[{idx+1:02d}] 文件夹 {folder:>4} | "
            f"平均误差 = {mean_error:.4f} px | "
            f"最大误差 = {max_error:.4f} px | "
            f"评价: {level}"
        )

    # 自动给出可疑组
    suspect_groups = []
    for item in error_list_sorted:
        if item["mean_error"] > 1.0:
            suspect_groups.append(item)

    print("\n" + "=" * 60)
    print("问题组分析")
    print("=" * 60)
    if len(suspect_groups) == 0:
        print("未发现明显异常组。")
    else:
        print("以下组建议重点检查，可能存在问题：")
        for item in suspect_groups:
            print(
                f" - 文件夹 {item['folder']}：平均误差 {item['mean_error']:.4f} px，"
                f"最大误差 {item['max_error']:.4f} px，评价：{evaluate_error_level(item['mean_error'])}"
            )

        print("\n建议检查这些组的：")
        print("  1. 图像是否模糊")
        print("  2. 棋盘格是否过斜、过小或太靠边")
        print("  3. 是否有反光、阴影、曝光不均")
        print("  4. 棋盘格角点在边缘区域是否漂移")
        print("  5. 是否应该先剔除这些组，再重新标定")

    # 保存误差报告
    report_path = os.path.join(folder_path, "reprojection_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("整体标定结果\n")
        f.write("=" * 60 + "\n")
        f.write(f"RMS 重投影误差: {ret}\n")
        f.write(f"有效图像数量: {valid_count}\n")
        f.write("内参矩阵:\n")
        f.write(str(mtx) + "\n")
        f.write("畸变系数:\n")
        f.write(str(dist) + "\n\n")

        f.write("逐张图像重投影误差（按平均误差从大到小排序）\n")
        f.write("=" * 60 + "\n")
        for idx, item in enumerate(error_list_sorted):
            f.write(
                f"[{idx+1:02d}] 文件夹 {item['folder']} | "
                f"平均误差 = {item['mean_error']:.4f} px | "
                f"最大误差 = {item['max_error']:.4f} px | "
                f"评价: {evaluate_error_level(item['mean_error'])}\n"
            )

        f.write("\n问题组分析\n")
        f.write("=" * 60 + "\n")
        if len(suspect_groups) == 0:
            f.write("未发现明显异常组。\n")
        else:
            for item in suspect_groups:
                f.write(
                    f"文件夹 {item['folder']}：平均误差 {item['mean_error']:.4f} px，"
                    f"最大误差 {item['max_error']:.4f} px，评价：{evaluate_error_level(item['mean_error'])}\n"
                )

    print(f"\n[INFO] 重投影误差报告已保存: {report_path}")

    saveCameraInnerParams(camera_inner_param_path, mtx, dist)
    return mtx, dist


if __name__ == '__main__':
    folder_path = 'data/temp/'
    camera_inner_param_path = os.path.join(folder_path, 'calibration.yaml')
    notused = []
    CalibCameraInnerParams(folder_path, camera_inner_param_path, notused)