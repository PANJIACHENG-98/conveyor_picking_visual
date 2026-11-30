# 传送带工件抓取与空料位定位

这套视觉程序运行在 Jetson 上，支持 Intel RealSense 和奥比中光 RGB-D 相机，为机器人提供抓取点和放置点。机器人通过 ZeroMQ 发任务，每次请求处理一组彩色图和对齐后的深度图，并返回一个定位结果。

## 功能和技术路线

| 任务 | 功能 | 怎么算 |
| --- | --- | --- |
| `0` | 找工件抓取点 | YOLO 在整张彩色图中检测工件，再保留检测框中心落在蓝色抓取区域内的目标。程序优先尝试检测框中心离整张图底边中点最近的目标，将检测框与蓝框交集内的深度投影成点云，再用 Open3D 的 RANSAC 拟合主平面。返回第一个拟合成功的平面中心和有效半径。 |
| `1` | 找料盘空位 | OpenCV 识别四个 AprilTag，用标签区域的深度恢复三维中心，生成 3 行 × 6 列料位。YOLO 检测框的中心落入哪个格子，就把该格标为已占用。程序按配置的检查顺序返回第一个空位的三维中心。 |

相机 SDK 将深度图对齐到彩色图。程序用彩色内参和畸变系数把像素与深度还原成相机坐标，再用手眼外参 `T_head_camera` 转到机器人头部末端坐标系。机器人控制器负责使用返回结果执行后续动作。

## 直接运行

### 1. 选相机并核对配置

所有运行参数都在 [config/config.json](config/config.json)。把 `camera.active` 设为 `realsense` 或 `orbbec`，确认 `camera.profiles` 中对应的配置，再重启视觉服务。当前默认使用序列号 `262422076146` 的 D435，配置中已填入现场标定值。

| 配置项 | 怎么填 |
| --- | --- |
| `camera.profiles.<相机>.serial` | 相机序列号。只接一台对应型号且用于调试时可填 `null`。使用手眼外参时必须填写标定相机的序列号。 |
| `color`、`depth` | 相机支持的 `[宽, 高, FPS]`。深度流可使用不同于彩色流的原始分辨率。 |
| `intrinsics` | 彩色标定内参，含 `image_size`（与 `color` 的宽高一致）、3×3 `camera_matrix`、OpenCV 顺序的 `distortion`。填 `null` 时使用 SDK 可转换的出厂内参。 |
| `T_head_camera` | 当前安装的 4×4 相机到机器人头部末端变换，平移单位为米。填 `null` 可独立调试，机器人请求会收到 `calibration_required`。奥比中光配置默认留空。 |
| `item_roi`、`tag_roi` | 对应相机的工件抓取区、料盘检测区，格式为 `[x1, y1, x2, y2]`，原点在彩色图左上角。 |
| `model`、`detection` | 模型路径，以及两个任务共用的置信度、NMS IoU 和类别筛选。 |
| `tag.check_order` | 料位搜索顺序。格号按从左到右、从上到下编号 `0` 至 `17`。 |
| `display` | 显示缩放比例、是否打开调试点云、是否强制无窗口。 `remote_mode` 为 `null` 时根据终端环境自动选择。 |

工件要进入传送带检测区域。做空位检测时，料盘上的四个 `AprilTag 16h5`（ID `0`、`1`、`2`、`3`）都要出现在料盘检测区域内。网格按上排 `0 1`、下排 `2 3` 推算。

### 2. 启动视觉服务

当前 Jetson 已配好 Miniconda 的 `cv` 环境。启动脚本会自己激活该环境。

```bash
cd ~/conveyor_picking
./start_camera.sh -d
```

看到 `[INFO] 相机启动成功` 后，服务就可以接收请求。Jetson 桌面下可看彩色和深度窗口，通过 SSH 启动时默认使用无窗口模式。

```bash
./start_camera.sh       # 后台启动
./start_camera.sh -s    # 停止
./start_camera.sh -r    # 后台重启
tail -f log/camera.log  # 查看启动和任务日志
```

### 3. 在另一个终端发送任务

```bash
cd ~/conveyor_picking
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate cv
python main_robot.py
```

输入 `0` 并回车查工件，输入 `1` 并回车查空位，输入 `q` 退出。同机测试默认连接 `tcp://127.0.0.1:5555`。从机器人控制器连接时，在控制器使用的 `config/config.json` 中把 `network.server_host` 改为 Jetson 的 IP，双方使用相同的 `network.port`。单独运行测试客户端只需要 `pyzmq`。

## 机器人通信和结果

视觉服务默认在所有网卡监听 TCP `5555`，由 `network.bind_host` 和 `network.port` 决定。客户端每次发送一条 JSON 请求，收到回复后再发下一条。

```json
{"task": "0"}
```

空位检测发 `{"task": "1"}`。下面是一条工件定位成功的示例回复。

```json
{"task": "0", "msg": "ok", "xyz": [0.751, 0.028, 0.303], "radius": 0.039}
```

- `xyz` 是机器人头部末端坐标系下的 `[x, y, z]`，单位为米。
- `radius` 是工件平面内点到中心距离的 95% 分位数，单位为米。空位任务的 `radius` 为 `null`。
- 控制器只在 `msg` 为 `ok` 且 `xyz` 有三个有效数值时使用坐标。任务失败时 `xyz` 和 `radius` 为 `null`。

需要结构化诊断时，可以给原有请求加 `request_id`，例如 `{"task":"0","request_id":"pick-001"}`。回复额外带请求回显、`server_boot_id`、`action_status`、`error_code`、`observation_code`、`usable` 及采集信息。带坐标的采集记录用 `frame_id=robot_head` 标明视觉端已应用手眼外参。空位成功时会附带固定格号 `slot_id`。

视觉服务接收任务后清理 SDK 中已排队的帧，再等待新的一组对齐帧。`frame_age_ms` 按 Jetson 单调时钟从 SDK 帧交付时刻计时。`network.processing_timeout_ms` 是服务端处理预算，`network.capture_timeout_ms` 限制单次取帧，`network.timeout_ms` 是客户端等待上限。请求可用 `timeout_ms` 缩短处理预算，或用 `robot_stationary=false` 明确拒绝在机器人运动中采集。

任务 0 用 `piston.nominal_radius_mm` 设置活塞先验半径，用 `piston.radius_tolerance_percent` 设置允许的相对偏差。当前 40 mm、12.5% 对应 35–45 mm，含两个端点。超差的候选会被跳过，继续检查下一个候选。`radius` 返回点云实测的有效半径，扩展回复另附 `nominal_radius_m`。这是视觉筛选的初始阈值，可用现场活塞样本验证后再调整。

若需启用多帧静止判定，现场设定 `piston.stationarity` 的 `sample_count`、`min_span_ms`、`min_iou`、`max_shift_px` 和 `max_shift_m`。留空时沿用单帧检测，静止状态为 `null`。

| 常见状态 | 含义 |
| --- | --- |
| `no_target` | 工件检测区域里没有符合阈值的目标 |
| `outside_roi` | 检测到的工件都在抓取区域外 |
| `no_valid_plane` | 候选工件的深度覆盖率或平面拟合质量不足 |
| `radius_out_of_range` | 有合格平面的候选全部超出先验半径允许范围 |
| `target_moving` / `target_unstable` | 多帧中目标移动，或无法连续确认同一目标 |
| `tag_incomplete` / `tag_plane_incomplete` / `tag_ambiguous` | 标签缺失、深度不足或出现重复标签 ID |
| `slot_unverified` | 码位超出画面、深度不足或疑似被遮挡，且当前没有可用空位 |
| `no_empty_roi` | 按配置顺序检查后没有可返回的空位 |
| `calibration_required` | 当前相机配置未填写手眼外参，服务暂时无法返回末端坐标 |
| `camera_unavailable` / `capture_failed` / `processing_timeout` | 相机未就绪、未取得有效帧或处理结果超过预算 |

## 调试现场画面

- 最新的工件结果图在 `debug/item.png`，空位结果图在 `debug/tag.png`。先看框和网格是否对准现场。
- 红点表示检测框中心。调整蓝色检测区域后，用结果图核对目标是否落在预期范围。
- 如果日志出现 `Device or resource busy`，等相机空闲后再试。运行中的轴承视觉流如果正在用同一台 D435，继续让它使用相机。

相机空闲时，也可以单独调试任一任务。选择下面一条命令，按空格或回车处理当前画面，按 `q` 或 `Esc` 退出。独立调试输出的是相机坐标，单位为米。

```bash
python -m tasks.item_detect
python -m tasks.tag_detect
```

采集标定图时运行 `python tools/save_orbbec_calibration_images.py`。脚本使用配置选定的相机，将图像和出厂内参存到 `tools/data/<相机>_calibration/`。标定完成后，将彩色内参以及平移已换算为米的外参填写到对应相机配置。

## 重建 Miniconda 环境

已有 `cv` 环境的机器可以跳过。当前 Jetson AGX Orin 使用 JetPack 5.1.2、CUDA 11.4 和 Python 3.8。安装 Linux ARM64 版 Miniconda 后，用清华镜像创建环境。PyTorch 和 torchvision 使用与 JetPack 匹配的本地 wheel，其他 Python 包使用清华 PyPI 源。

```bash
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda create -n cv --override-channels \
  -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge \
  python=3.8 pip=24.3.1 -y
conda activate cv
python -m pip config --site set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

# 换机时把这个路径改为本机 Jetson wheel 所在的目录。
wheel_dir=/home/robot/Work/bearing_vision_20261124/downloads
python -m pip --isolated install --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  "$wheel_dir/torch-2.1.0a0+41361538.nv23.06-cp38-cp38-linux_aarch64.whl" \
  "$wheel_dir/vision-0.16.1/dist/torchvision-0.16.1-cp38-cp38-linux_aarch64.whl" \
  numpy==1.23.5 opencv-python==4.11.0.86 open3d==0.18.0 \
  pyzmq==25.1.2 ultralytics==8.4.41 polars==1.8.2
python -m pip install pyrealsense2==2.55.1.6486  # RealSense
python -m pip install pyorbbecsdk2==2.1.3       # 奥比中光 SDK v2 机型
python -m pip check
```

安装实际使用的相机 SDK 即可。当前默认模型是 [weights/best.pt](weights/best.pt)。如果需要 TensorRT 加速，可在目标 Jetson 上使用本机 JetPack 配套的 TensorRT Python 绑定，并运行 `python tools/convert_engine.py` 从 `weights/best.onnx` 构建 `weights/item_jetson.engine`。程序优先尝试 `model.engine` 指定的本机引擎，加载失败时回到 `model.weights`。

## 本机 Git 代理

在本机访问 GitHub 前，在当前终端运行 `source scripts/proxy.sh on`。脚本包含本机代理地址和 Git 身份，由本机保存。仓库保留默认权重及 TensorRT 构建所需的 `best.onnx` 和 `item.engine`，运行产生的图像、日志和本机引擎由 `.gitignore` 排除。
