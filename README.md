# 传送带活塞抓取与空料位定位

这套视觉程序运行在 Jetson 上，支持 Intel RealSense 和奥比中光 RGB-D 相机，通过 ZeroMQ 提供活塞检测和已有料盒空位检测。V1 支持单次观察、后台连续检测及按帧查询，浏览器可以独立查看 MJPEG 画面。

## 功能和技术路线

| 任务 | 功能 | 怎么算 |
| --- | --- | --- |
| V1 `101` | 单次观察活塞 | YOLO 在整图找候选，按蓝色 ROI 筛选，从对齐深度拟合平面和圆。通过尺寸、静止和时效检查后，返回上表面中心及半径，并默认保存首选活塞的点云。 |
| V1 `108/109/110` | 连续观察活塞 | `108` 启动同一检测算法，`109` 查询新结果，`110` 停止。 |
| 旧 `0` | 找工件抓取点 | 保留检测框中心落在蓝色抓取区域内的目标。按检测框中心到图像底边中点的距离依次检查，从检测框与蓝框的交集生成点云，用 Open3D 的 RANSAC 拟合主平面。返回第一个通过平面和半径检查的候选。 |
| 旧 `1` | 找料盘空位 | OpenCV 识别四个 AprilTag，用标签区域的深度恢复三维中心，生成 3 行 × 6 列料位。YOLO 检测框的中心落入哪个格子，就把该格标为已占用。程序按配置的检查顺序返回第一个空位的三维中心。 |

相机 SDK 将深度图对齐到彩色图。程序用彩色内参和畸变系数把像素与深度还原成相机坐标，再用手眼外参 `T_head_camera` 转到机器人头部末端坐标系。机器人控制器负责使用返回结果执行后续动作。

## 直接运行

### 1. 选相机并核对配置

在 [系统配置](config/system_config.json) 里选相机、核对标定和网络。在 [调优配置](config/tuning_config.json) 里调整检测阈值、点云拟合、静止判定和预览帧率。修改后重启视觉服务。当前使用序列号为 `262422076146` 的 D435 和现场标定值。各字段和调整效果见 [配置参数表](config/README.md)。

工件要进入传送带检测区域。做空位检测时，料盘上的四个 `AprilTag 16h5`（ID `0`、`1`、`2`、`3`）都要出现在料盘检测区域内。网格按上排 `0 1`、下排 `2 3` 推算。

### 2. 启动视觉服务

当前 Jetson 已配好 Miniconda 的 `cv` 环境。启动脚本会自己激活该环境。

```bash
cd ~/conveyor_picking
./scripts/start_camera.sh -d
```

看到 `模型预热完成` 和 `[INFO] 相机启动成功` 后，可用任务 `100` 确认 `service_ready=true`。当前配置优先加载 `weights/item_jetson.engine`，加载失败时用 `weights/best.pt`。看启动日志中的实际模型文件名确认后端。浏览器预览地址是 `http://Jetson_IP:8088/stream.mjpg`。

```bash
./scripts/start_camera.sh       # 后台启动
./scripts/start_camera.sh -s    # 停止
./scripts/start_camera.sh -r    # 后台重启
tail -f log/camera.log          # 查看启动和任务日志
```

### 3. 在另一个终端发送任务

```bash
cd ~/conveyor_picking
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate cv
python main_robot.py
```

输入 `100` 查状态，`101` 做一次 V1 活塞观察。连续观察在同一客户端依次输入 `108` 启动、`109` 查询新帧、`110` 停止。输入 `0` 查旧协议工件，`1` 查旧协议空位，`q` 退出。单次观察也可直接运行下列命令，默认保存首选活塞点云。

```bash
python main_robot.py 101
python main_robot.py 101 --no-save-point-cloud
```

同机测试默认连接 `tcp://127.0.0.1:5555`。在远端使用联调客户端时，设置 `network.server_host` 为 Jetson 的 IP，双方使用相同的 `network.port`，客户端用本地相机和标定配置核对服务器摘要。可用 `--profile-revision` 指定已确认的配置版本。联调客户端只需要 `pyzmq`。

## 机器人通信和结果

服务默认在 TCP `5555` 上监听，以 `protocol_version: 1` 识别 V1 请求。旧端继续发送 `{"task":"0"}` 或 `{"task":"1"}`。请求和回复的完整定义见 [K2 视觉通信与状态机对接手册](doc/K2_视觉通信与状态机对接手册.md)。本版本的 V1 能力为 `100/101/108/109/110`，`108` 的检测类型为 `101`。料盒几何和码位记录来源留空，V1 任务 `104` 返回 `-1105`，空位联调使用旧任务 `1`。

### V1 请求与回复

先发状态查询，从 `data.profiles` 核对相机、标定、`head_end`、米制单位、图像年龄上限及 `profile_revision`。每条新请求使用唯一的 `request_id`。

```json
{"protocol_version":1,"request_id":"bench:1","task_code":100,"task_run_id":null,"action_status":null,"error_code":null,"message":null,"data":{}}
```

机器人在停稳并保存观察位姿后发送 `101` 或 `108`，请求 `data` 包含 `profile_id`、`profile_revision`、`pose_revision` 和 `size_tolerance_pct`。`108` 还需 `"detector_task_code":101`。用启动回复中的 `task_run_id` 发 `109` 或 `110`。首次查询的 `data` 用 `{"after_frame_seq":null}`，之后传最后接收的帧号，只接收更新的观察。停止请求用 `data={}`。

```json
{"protocol_version":1,"request_id":"bench:3","task_code":109,"task_run_id":"run-example","action_status":1002,"error_code":0,"message":null,"data":{"frame_seq":42,"frame_age_ms":78,"observation_code":0,"targets":[{"target_id":"piston-1","position_m":[0.751,0.028,0.303],"orientation_xyzw":null,"radius_m":0.04}]}}
```

- `observation_code=0` 时，`101` 和 `109` 按检测框中心到整张彩色图底边中点的欧式距离，从近到远返回通过视觉检查的候选。第一项 `targets[0]` 是首选。视觉端已应用手眼外参，控制器用本批次的位姿快照将候选坐标转换到 `base0`，按返回顺序检查可达性和碰撞。
- 观察码 `1` 无目标、`2` 确认运动、`3` 拟合质量不足、`5` 关联不唯一、`6` 停带反馈未确认、`7` 超出 ROI、`11` 等待新帧或稳定窗口、`12` 可靠实测半径超差。这些结果使用 `error_code=0` 和空 `targets`。图像过期返回 `-1112`，相机故障或超时也会给出错误码。
- Jetson 分别检查彩色帧和深度帧的时间戳，两路都更新时才发布新帧。RealSense 使用 SDK 记录的帧到达时间，帧计数回退留在日志里。帧龄用 Jetson 单调时钟估算，计入一帧周期的裕量。控制器再计入请求往返与收件后等待时间。姿态或场景变化后，停止旧批次并按新的位姿快照建立批次。
- 先验半径为 35 mm 时，`size_tolerance_pct=5` 允许实测 33.25–36.75 mm，含边界。联调客户端从调优配置读取默认百分比，可通过 `--size-tolerance-pct` 指定本次值。静止检查使用 [调优配置](config/tuning_config.json) 的 `vision_v1.stability`。默认由控制器确认停带条件。
- 任务 `100` 可带 `{"debug_query":{"task_run_id":"run-example","frame_seq":42}}` 或 `{"debug_query":{"request_id":"bench:3"}}`。服务进程保留最近 512 条帧诊断和 512 条请求诊断，可查看尺寸、质量和稳定性记录。模型文件、标定和有效配置变化会生成新的 `profile_revision`。连续任务占用检测器时，其他观察请求返回 `-1114`。

### 旧协议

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

相机持续获取最新对齐帧，旧任务也从接收请求后的新帧开始处理。`network.processing_timeout_ms` 是服务端处理预算，`network.capture_timeout_ms` 限制单次取帧，`network.timeout_ms` 是客户端等待上限。请求可用 `timeout_ms` 缩短处理预算，或用 `robot_stationary=false` 明确拒绝在机器人运动中采集。

任务 0 用 `piston.nominal_radius_mm` 和 `piston.radius_tolerance_percent` 筛选候选半径。实测超差时继续检查下一个候选。`radius` 返回点云实测的有效半径，扩展回复另附 `nominal_radius_m`。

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

- 浏览器访问 `http://Jetson_IP:8088/stream.mjpg`。左上角显示实际 MJPEG 编码帧率，上限默认 5 FPS。
- `108` 持续更新标注画面，使用 `110` 停止。`101` 每次请求完成一次观察，网页保留最后一帧标注结果并显示 `SNAPSHOT`，直到下一批检测开始或相机断开。旧任务 `0/1` 的结果图停留 3 秒。
- 绿框表示 YOLO 找到的候选。V1 标注会显示几何筛选的结果，例如 `PLANE 24% / 30%`。选中的目标用红框和 `SELECTED` 标出，其余通过所有检查的候选标为 `READY`。
- `3D OK` 表示当前帧的深度、平面、圆轮廓和半径已通过检查。候选还要通过多帧静止检查，才会进入 `READY` 或 `SELECTED`。
- `108` 首次按离图像底边中点的距离选中目标。只要它仍通过当前帧的检查，网页红框就跟着它。失效时移除红框，等同一个替补连续 3 帧排在首位后再显示。机器人的 `109` 返回列表仍按当前帧距离排序，红框对应的目标可在诊断里查 `preview_selected_target_id`。
- V1 的白色十字标出检测框中心，用于图像中的距离排序。红点和青色线分别是通过几何检查的拟合圆心和圆周在原图中的投影，斜视时可呈椭圆。橙色线显示圆轮廓或半径超限的拟合结果，供排查。
- `PLANE` 显示平面内点率及下限。`RIM 32.0% / 30.0%` 显示圆轮廓的相对残差及上限。`RIM NO FIT` 表示外缘点不足或无法拟合。
- 旧任务的结果图保存在 `debug/item.png`、`debug/tag.png`。
- 旧任务的红点表示检测框中心。调整蓝色检测区域后，用结果图核对目标是否落在预期范围。
- 如果日志出现 `Device or resource busy`，等相机空闲后再试。运行中的轴承视觉流如果正在用同一台 D435，继续让它使用相机。

相机空闲时，也可以单独调试任一任务。选择下面一条命令，按空格或回车处理当前画面，按 `q` 或 `Esc` 退出。独立调试输出的是相机坐标，单位为米。

```bash
python -m tasks.item_detect
python -m tasks.tag_detect
```

采集标定图时运行 `python tools/save_orbbec_calibration_images.py`。脚本使用配置选定的相机，将图像和出厂内参存到 `tools/data/<相机>_calibration/`。标定完成后，将彩色内参以及平移已换算为米的外参填写到对应相机配置。

### 保存并查看首选活塞的点云

重启视觉服务加载代码，再从项目目录运行以下命令。任务 `101` 选出 `SELECTED` 活塞时，客户端会打印 `debug/point_clouds/` 下的导出目录。点云和网页标注结果来自同一帧。

```bash
conda activate cv
python main_robot.py 101
python -m tools.view_point_cloud
python -m tools.view_point_cloud --layer inliers
```

- `input.ply` 保存实际送入 RANSAC 平面拟合的有效深度点，包含原图颜色。
- `plane_inliers.ply` 保存 RANSAC 保留的平面内点，圆拟合使用这组点。
- `metadata.json` 记录 `target_id`、帧号、检测框和点数。PLY 使用相机坐标系，单位为米。

查看器默认打开最近一次导出，也可以在命令后加指定目录或 PLY 文件路径。桌面中可旋转、缩放点云。通过 SSH 时可加 `--stats` 查看点数和坐标范围，或者把导出目录复制到有桌面的机器查看。任务 `101` 默认在选出首选活塞时保存点云。临时关闭可运行 `python main_robot.py 101 --no-save-point-cloud`。
查看器默认在深色背景上同时显示两类点，平面内点为亮青色，其余输入点为亮橙色。可用 `--layer input` 或 `--layer inliers` 单独查看。

## 离线协议测试

已测耗时、检测频率和后续任务的测量项目见 [视觉任务性能记录](doc/视觉任务性能记录.md)。

```bash
conda activate cv
python -m unittest discover -s tests -v
```

测试使用合成 RGB-D 和进程内的 ZeroMQ，覆盖新旧协议、尺寸和稳定性检查、手眼转换、帧时效及批次停止。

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

安装实际使用的相机 SDK 即可。当前使用 RealSense。部署已有 TensorRT 引擎时，用与构建时匹配的 JetPack 和 TensorRT Python 绑定。

## TensorRT 部署和重建

| 文件 | 用途 |
| --- | --- |
| `weights/item_jetson.engine` | 当前 Jetson 的 TensorRT 推理模型，随仓库提交。 |
| `weights/best.pt` | PyTorch 回退权重，也可用于重新导出 ONNX。 |
| `weights/best.onnx` | 供构建引擎用的原始 ONNX，仓库版本为 opset 20。 |

当前引擎是 YOLO26s，使用 TensorRT 8.5.2 和固定的 640×640 网络输入，仍由 Ultralytics 做 NMS。相机彩色图仍按系统配置采集，预处理负责把图像缩放和填充到模型输入大小。已有兼容引擎时，可直接按 [启动步骤](#2-启动视觉服务) 运行。

在当前 Jetson 上重建时，从 `best.pt` 导出 opset 17，再由本机 `trtexec` 构建 FP16 引擎。临时目录保留原有 ONNX，脚本构建成功后才替换 `weights/item_jetson.engine`。

```bash
conda activate cv
python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple onnx==1.17.0
build_dir="$(mktemp -d /tmp/piston-trt.XXXXXX)"
cp weights/best.pt "$build_dir/best.pt"
yolo export model="$build_dir/best.pt" format=onnx device=cpu \
  imgsz=640 batch=1 dynamic=False half=False opset=17 \
  simplify=False end2end=False nms=False
python tools/convert_engine.py --onnx "$build_dir/best.onnx"
```

已有本机 plan 时，使用 `python tools/convert_engine.py --onnx /路径/best.onnx --plan /路径/item.plan`。两个文件应来自同一次构建，脚本从 ONNX 读取类别和输入尺寸等元数据。

可在不打开相机的情况下先预热新引擎。看到输出 `engine` 后，再重启视觉服务。固定了 `profile_revision` 的控制器需通过任务 `100` 核对更新后的版本。

```bash
python -c "from tasks.item_detect import load_item_model; model = load_item_model(model_path='weights/item_jetson.engine'); print(model.predictor.model.format)"
```

## 本机 Git 代理

在本机访问 GitHub 前，在当前终端运行 `source scripts/proxy.sh on`。脚本包含本机代理地址和 Git 身份。仓库可提交该脚本、`best.pt`、`best.onnx` 和这台 Jetson 使用的 `item_jetson.engine`。运行产生的图像、点云、日志和中间 plan 由 `.gitignore` 排除。
