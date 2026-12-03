# 离线手眼标定（Eye-in-Hand）
# 读取数据目录中的 camera_intrinsics.yaml、分组棋盘格照片及对应的机器人位姿。
# 位姿可从每组 pose.txt 或数据目录的 pose.json 读取。使用 --data-dir 指定这组标定数据。
# 通过 PnP 求标定板到相机的位姿，再用 OpenCV 的 Tsai 方法求相机到机器人末端的 4×4 外参。
# 脚本将矩阵写入数据目录的 RobotCalibration.yml，键为 M，并打印各组平移和旋转差异。
# 矩阵中的平移以毫米表示，填入运行配置 T_head_camera 前应换算为米。


import cv2
import numpy as np
import glob
from math import *
import os
import json
import argparse

# 
chess_board_x_corners_num = 11  # x方向“内角点”数量
chess_board_y_corners_num = 8   # y方向“内角点”数量
chess_board_len   = 20  # 相邻内角点间距，单位：mm


def print_title(msg):
    print("\n" + "="*60)
    print(msg)
    print("="*60)
def print_item(msg):
    print(" -", msg)
def print_vector(name, v, unit=""):
    v = np.asarray(v).reshape(-1)
    if unit:
        print(f"   {name}: [{v[0]:.2f}, {v[1]:.2f}, {v[2]:.2f}] {unit}")
    else:
        print(f"   {name}: [{v[0]:.4f}, {v[1]:.4f}, {v[2]:.4f}]")


def rotation_matrix_to_angle(R):                      # 将旋转矩阵转换为等效旋转角
    """返回旋转角（degree），用于误差解释"""          
    cos_theta = (np.trace(R) - 1) / 2                 # 根据旋转矩阵迹计算 cos(theta)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)        # 限制取值范围，避免数值误差导致 arccos 出错
    return np.degrees(np.arccos(cos_theta))          # 计算旋转角（弧度→角度）并返回

# 读取相机内参(在相机标定时获得)
def getCameraInnerParams(filename):                   # 从 OpenCV 标定文件中读取相机内参
    infile=cv2.FileStorage(filename,cv2.FILE_STORAGE_READ)  # 以只读方式打开标定文件
    camera_K = infile.getNode('cam_K').mat()          # 读取相机内参矩阵 K（3×3）
    camera_kc = infile.getNode('cam_kc').mat()        # 读取畸变系数（k1,k2,p1,p2,k3）
    print('camera_K: ',camera_K)                      # 打印相机内参矩阵
    print('camera_kc: ',camera_kc)                    # 打印畸变参数
    return camera_K,camera_kc                         # 返回内参矩阵和畸变系数


#用于根据欧拉角计算法兰坐标系到基座坐标系旋转矩阵
def myRPY2R_robot(x, y, z):                              # 根据欧拉角(rx, ry, rz)计算旋转矩阵
    '''
    标准的公式
    '''
    Rx = np.array([[1, 0, 0],                            # 绕 X 轴旋转的旋转矩阵
                   [0, cos(x), -sin(x)],                 # X 轴旋转：影响 Y、Z
                   [0, sin(x), cos(x)]])
    Ry = np.array([[cos(y), 0, sin(y)],                  # 绕 Y 轴旋转的旋转矩阵
                   [0, 1, 0],                             # Y 轴旋转：X、Z 改变
                   [-sin(y), 0, cos(y)]])
    Rz = np.array([[cos(z), -sin(z), 0],                 # 绕 Z 轴旋转的旋转矩阵
                   [sin(z), cos(z), 0],                  # Z 轴旋转：X、Y 改变
                   [0, 0, 1]])
    '''
    先绕自身 X 轴旋转（Roll）, 再绕自身 Y 轴旋转（Pitch）, 最后绕自身 Z 轴旋转（Yaw）
    在世界坐标系下, 先绕 X 轴, 再绕 Y 轴, 最后绕 Z 轴
    '''
    R = Rz@Ry@Rx                                         # 绕动轴 z→y→x，等价定轴 x→y→z（Fanuc / Rokae 常用）
    #R = Rx@Ry@Rz                                        # 绕动轴 x→y→z，等价定轴 z→y→x（图灵机械臂常用）
    return R                                             # 返回 3×3 旋转矩阵


#用于根据位姿计算变换矩阵
'''
旋转角：刚体绕某一根轴旋转了多少角度
欧拉角：三个旋转角的组合，三个按顺序执行的旋转角
旋转矩阵 = 3 个旋转角对应的矩阵按顺序相乘
'''
def pose_robot(Tx, Ty, Tz, rx, ry, rz):                  # 根据位姿参数构造 4×4 齐次变换矩阵
    Tx = Tx * 1000                                       # X 方向平移：米 → 毫米
    Ty = Ty * 1000                                       # Y 方向平移：米 → 毫米
    Tz = Tz * 1000                                       # Z 方向平移：米 → 毫米
    thetaX = rx                                          # 绕 X 轴旋转角（弧度）
    thetaY = ry                                          # 绕 Y 轴旋转角（弧度）
    thetaZ = rz                                          # 绕 Z 轴旋转角（弧度）
    R = myRPY2R_robot(thetaX, thetaY, thetaZ)            # 根据欧拉角计算旋转矩阵
    t = np.array([[Tx], [Ty], [Tz]])                     # 构造平移向量（3×1）
    RT1 = np.column_stack([R, t])                        # 将 R 和 t 按列拼接成 [R|t]
    RT1 = np.row_stack((RT1, np.array([0,0,0,1])))       # 补齐最后一行，形成 4×4 齐次矩阵
    return RT1                                           # 返回位姿变换矩阵


# 标定物到相机的RT矩阵
def get_RT_from_chessboard(img_path,chess_board_x_corners_num,chess_board_y_corners_num,chess_board_len,camera_K,camera_distCoffes):  # 通过棋盘格图像计算标定物到相机的外参 RT
    '''
    :param img_path: 读取图片路径
    :param chess_board_x_corners_num: 棋盘格x方向内角点数
    :param chess_board_y_corners_num: 棋盘格y方向内角点数
    :param K: 相机内参
    :param chess_board_len: 单位棋盘格长度,mm
    :return: 相机外参
    '''
    img=cv2.imread(img_path)                              # 读取标定图片
    print(img_path)                                      

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)         # 将彩色图转换为灰度图
    size = gray.shape[::-1]                              # 获取图像尺寸（宽，高）
    ret, corners = cv2.findChessboardCorners(gray, (chess_board_x_corners_num, chess_board_y_corners_num), None)  # 查找棋盘格内角点
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 30, 0.1)  # 角点亚像素优化终止条件，设置角点优化的停止条件：最多迭代30次，或者角点位置变化小于0.1像素就停止
    corners = cv2.cornerSubPix(gray,corners,(11,11),(-1,-1),criteria)      # 对检测到的角点进行亚像素级精细化，使角点位置精确到“不到1个像素”的精度
    index = 0                                             # 初始化角点编号
    for corner in corners:                               # 遍历所有检测到的角点
        cv2.circle(img,(int(corner[0][0]),int(corner[0][1])),3,(0,255,0),1) # 在图像上绘制角点位置
        cv2.putText(img,str(index),(int(corner[0][0]),int(corner[0][1])),1,1,color=(0,255,0),thickness=1)  # 标注角点编号
        index = index + 1                                # 角点编号递增

    folder_name = img_path.split('/')[-2]                # 获取图片所在文件夹名作为标识

    save_path = './data/calibration/' + folder_name+'.jpg'  # 构造角点可视化结果保存路径
    cv2.imwrite(save_path,img)                           # 保存带角点标注的图片


    corner_points=np.zeros((2,corners.shape[0]),dtype=np.float64)  # 创建二维像素角点数组（2×N）
    for i in range(corners.shape[0]):                    # 遍历角点
        corner_points[:,i]=corners[i,0,:]                # 提取每个角点的像素坐标(u,v)
    object_points=np.zeros((3,chess_board_x_corners_num*chess_board_y_corners_num),dtype=np.float64)  # 创建棋盘格三维点数组
    flag=0                                               # 初始化三维点索引
    for i in range(chess_board_y_corners_num):           # 按棋盘格行方向遍历
        for j in range(chess_board_x_corners_num):       # 按棋盘格列方向遍历
            # object_points[:2,flag]=np.array([(chess_board_x_corners_num-j-1)*chess_board_len,(chess_board_y_corners_num-i-1)*chess_board_len])  # 翻转坐标系的另一种写法
            object_points[:2,flag]=np.array([(j)*chess_board_len,(i)*chess_board_len])  # 构造棋盘格平面三维点（Z=0，单位mm），每个角点之间间隔 chess_board_len
                                                                                        # 第 j 列对应 X=j*格子长度，第 i 行对应 Y=i*格子长度，棋盘是平面所以 Z=0（单位 mm）
            flag+=1                                      # 点索引递增
    ## 示例：object_points.T = [[0,0,0],[25,0,0],[50,0,0]]      # 棋盘格真实三维坐标(mm) 
    #       corner_points.T = [[523.4,312.7],[548.8,311.9],[574.9,310.6]]  # 图像像素坐标                                   
    retval,rvec,tvec  = cv2.solvePnP(object_points.T,corner_points.T, camera_K, camera_distCoffes)  # 使用PnP求解棋盘格到相机的位姿

    RT=np.column_stack(((cv2.Rodrigues(rvec))[0],tvec))   # 将旋转向量转为旋转矩阵并与平移向量拼接
    RT = np.row_stack((RT, np.array([0, 0, 0, 1])))       # 扩展为4×4齐次变换矩阵

    return RT                                            # 返回标定物到相机的RT矩阵

# 手眼标定
def HandEyeCalibration(folder_path,camera_inner_param_path,notused):  # 计算相机相对于机械臂末端的位姿（Eye-in-Hand）
    R_all_end_to_base=[]   # 存储每一组 末端→基座 的旋转矩阵
    T_all_end_to_base=[]   # 存储每一组 末端→基座 的平移向量
    R_all_chess_to_cam=[]  # 存储每一组 标定板→相机 的旋转矩阵
    T_all_chess_to_cam=[]  # 存储每一组 标定板→相机 的平移向量
    
    camera_K,camera_distCoffes=getCameraInnerParams(camera_inner_param_path)  # 读取相机内参和畸变参数
    folders_t = os.listdir(folder_path)  # 获取所有数据文件夹
    folders = []  # 用于保存有效的数据文件夹
    t = 0
    for folder in folders_t:
        path = os.path.join(folder_path,folder)  # 当前文件夹路径
        if os.path.isfile(path):
            continue  # 如果是文件则跳过
        if t in notused:
            t += 1
            continue  # 跳过不使用的数据组
        folders.append(folder)  # 记录有效数据组
        t += 1
    folders = sorted(folders, key=lambda x: int(x))  # 按数字顺序排序数据组
    #print(folders)
    for folder in folders:
        path = os.path.join(folder_path,folder)  # 当前数据组路径
        if os.path.isfile(path):
            continue
        img_path = os.path.join(folder_path,folder) + '/saved_rgb_image.jpg'  # 棋盘格图像路径
        pos_path = os.path.join(folder_path,folder) + '/pose.txt'  # 机械臂位姿文件路径
        robot_pose = []
        if os.path.exists(pos_path) == False:
            # 读取 JSON 文件
            with open(folder_path + '/pose.json', 'r', encoding='utf-8') as file:
                data_from_file = json.load(file)  # 读取机械臂位姿数据
                # print("从文件中读取的 JSON 数据：")
                # print(data_from_file)
                robot_pose = [data_from_file['A0_cal_' + folder]['xyz'][0], data_from_file['A0_cal_' + folder]['xyz'][1], data_from_file['A0_cal_' + folder]['xyz'][2], 
                              data_from_file['A0_cal_' + folder]['kps'][0], data_from_file['A0_cal_' + folder]['kps'][1], data_from_file['A0_cal_' + folder]['kps'][2]]  # 提取位置和姿态
        else:
            # 机械臂基坐标系到法兰变换矩阵
            robot_pose = np.loadtxt(pos_path, dtype=np.float32, delimiter=' ')  # 读取机械臂末端位姿（x,y,z,r,p,y）
        RT_end_to_base =pose_robot(robot_pose[0], robot_pose[1], robot_pose[2], robot_pose[3], robot_pose[4], robot_pose[5])  # 计算 末端→基座的RT矩阵
        print("***********************************")
        print(robot_pose)  # 打印机械臂位姿
        print('RT_end_to_base : \n',RT_end_to_base )  # 打印末端到基座到变换
        R_all_end_to_base.append(RT_end_to_base [:3,:3])  # 保存旋转矩阵
        T_all_end_to_base.append(RT_end_to_base [:3,3].reshape((3,1)))  # 保存平移向量
        # 标定板坐标系到相机变换矩阵
        RT_chess_to_cam = get_RT_from_chessboard(img_path,chess_board_x_corners_num,chess_board_y_corners_num,chess_board_len,camera_K,camera_distCoffes)  # 计算 标定板→相机 的RT
        # print('RT_chess_to_cam: \n',RT_chess_to_cam)
        R_all_chess_to_cam.append(RT_chess_to_cam[:3,:3])  # 保存旋转矩阵
        T_all_chess_to_cam.append(RT_chess_to_cam[:3,3].reshape((3,1)))  # 保存平移向量

    method = cv2.CALIB_HAND_EYE_TSAI  # 选择 Tsai 手眼标定算法
    #method = cv2.CALIB_HAND_EYE_PARK
    #method = cv2.CALIB_HAND_EYE_HORAUD
    R,T=cv2.calibrateHandEye(R_all_end_to_base,T_all_end_to_base,R_all_chess_to_cam,T_all_chess_to_cam,method=method)  # 求解 相机→末端 的R,T

    RT_cam_to_end = np.column_stack((R,T))  # 拼接旋转和平移
    RT_cam_to_end=np.row_stack((RT_cam_to_end,np.array([0,0,0,1])))  # 构造4×4齐次矩阵
    
    print_title("【手眼标定最终结果】相机在机械臂末端的位置")
    t = RT_cam_to_end[:3, 3]  # 提取平移
    R = RT_cam_to_end[:3, :3]  # 提取旋转
    print_item("相机相对于机械臂末端的平移（单位：mm）")
    print_vector("平移 (x, y, z)", t, "mm")  # 输出相机位置
    angle = rotation_matrix_to_angle(R)  # 将旋转矩阵转换为旋转角
    print_item("相机相对于机械臂末端的旋转大小")
    print(f"   旋转角度 ≈ {angle:.2f} 度")  # 输出旋转角

    print("【手眼标定结果分析，仅作为参考，实际误差还需通过后续验证来评估】")

    #eye in hand: 计算每一组的RT_chess_to_base,理论上每一组chess_to_base都很接近
    i = 0
    RT_chess_to_base_sum=np.zeros((4, 4), dtype=float)  # 用于计算平均矩阵
    RT_chess_to_base_all=[]  # 保存每一组 标定板→基座 的RT
    for folder in folders:
        path = os.path.join(folder_path,folder)
        if os.path.isfile(path):
            continue
        # 法兰到基底
        # print(R_all_end_to_base[i].shape,T_all_end_to_base[i].shape)
        RT_end_to_base=np.column_stack((R_all_end_to_base[i],T_all_end_to_base[i]))  # 构造 末端→基座 RT
        RT_end_to_base=np.row_stack((RT_end_to_base,np.array([0,0,0,1])))  # 转换为4×4矩阵
        # 标定板到相机
        RT_chess_to_cam=np.column_stack((R_all_chess_to_cam[i],T_all_chess_to_cam[i]))  # 构造 标定板→相机 RT
        RT_chess_to_cam=np.row_stack((RT_chess_to_cam,np.array([0,0,0,1])))  # 转换为4×4矩阵
        RT_cam_to_end = np.column_stack((R,T))  # 相机→末端 RT
        RT_cam_to_end=np.row_stack((RT_cam_to_end,np.array([0,0,0,1])))  # 转换为4×4矩阵
        RT_chess_to_base=RT_end_to_base @ RT_cam_to_end @ RT_chess_to_cam  # 计算 标定板→基座
        RT_chess_to_base=np.linalg.inv(RT_chess_to_base)  # 求逆得到 基座→标定板
        RT_chess_to_base_sum = RT_chess_to_base_sum + RT_chess_to_base  # 用于计算均值
        RT_chess_to_base_all.append(RT_chess_to_base)  # 保存当前结果
        i=i+1

    #exit(0)
    RT_chess_to_base_avg = RT_chess_to_base_sum / i  # 计算平均变换矩阵
    print('标定板到法兰变换矩阵均值： \n',RT_chess_to_base_avg)


    print_title("【一致性检查】每一组标定的误差")
    for k in range(i):
        RT0 = RT_chess_to_base_all[k]  # 当前数据组RT
        diff_R = RT0[:3, :3] @ RT_chess_to_base_avg[:3, :3].T  # 旋转差
        diff_t = RT0[:3, 3] - RT_chess_to_base_avg[:3, 3]  # 平移差
        t_err = np.linalg.norm(diff_t)           # 计算平移误差(mm)
        r_err = rotation_matrix_to_angle(diff_R) # 计算旋转误差(度)
        print(f"第 {k+1:02d} 组数据：")
        print(f"   平移误差 ≈ {t_err:.2f} mm")
        print(f"   旋转误差 ≈ {r_err:.2f} °")
    
    print_title("【标定质量总结】RT_chess_to_base_all")
    
    t_errors = []  # 保存平移误差
    r_errors = []  # 保存旋转误差

    for k in range(i):
        RT0 = RT_chess_to_base_all[k]  # 当前数据组
        diff_R = RT0[:3, :3] @ RT_chess_to_base_avg[:3, :3].T  # 旋转差
        diff_t = RT0[:3, 3] - RT_chess_to_base_avg[:3, 3]  # 平移差
        t_errors.append(np.linalg.norm(diff_t))  # 平移误差 欧氏距离（Euclidean distance）
        r_errors.append(rotation_matrix_to_angle(diff_R))  # 旋转误差

    print_item(f"使用数据组数：{i} 组")
    print_item(f"平均平移误差：{np.mean(t_errors):.2f} mm")
    print_item(f"最大平移误差：{np.max(t_errors):.2f} mm")
    print_item(f"平均旋转误差：{np.mean(r_errors):.2f} °")
    print_item(f"最大旋转误差：{np.max(r_errors):.2f} °")

    return RT_cam_to_end  # 返回 相机→末端 的RT矩阵


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/calibration")
    parser.add_argument("--output", help="手眼外参 YAML 的输出路径")
    args = parser.parse_args()
    folder_path = os.path.join(args.data_dir, "")
    camera_inner_param_path = os.path.join(folder_path, "camera_intrinsics.yaml")
    output_path = args.output or os.path.join(folder_path, "RobotCalibration.yml")
    notused = []                                                      # 不参与手眼标定的数据组编号（可用于剔除异常数据）
    RT_cam_to_end = HandEyeCalibration(folder_path,camera_inner_param_path, notused)#.ravel()  # 计算相机相对于机械臂末端的RT矩阵
    matrix_str = np.array2string(RT_cam_to_end, separator=', ')       # 将矩阵转换为带逗号分隔的字符串形式
    # 打印带逗号的矩阵字符串
    print(matrix_str)                                                 # 输出RT矩阵到控制台
        
    fs = cv2.FileStorage(folder_path + '/RobotCalibration.yml',cv2.FileStorage_WRITE)  # 创建OpenCV文件存储对象用于写入标定结果
    fs.write("M",RT_cam_to_end)                                       # 将RT矩阵写入YAML文件，键名为"M"
    fs.release()                                                      # 关闭文件并保存

# 标定相机到机械臂末端的RT矩阵


# +x230, +x 46  

