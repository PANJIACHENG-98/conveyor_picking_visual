# 视觉任务包
# item_detect 对单帧活塞候选做检测和三维测量，piston_tracking 将候选关联到同一检测批次的历史帧。
# tag_detect 根据 AprilTag 和深度查找旧协议的料盒空位。任务模块的空间测量结果使用相机坐标和米制单位。
# main_camera 负责调用任务并应用手眼外参，utils.vision_service 负责管理批次和发布结果。
