# 多路口车流量统计系统（RK3588 板端）

[![CI](https://github.com/ImJRong/multi-road-crossing-vehicle-count-cpp/actions/workflows/ci.yml/badge.svg)](https://github.com/ImJRong/multi-road-crossing-vehicle-count-cpp/actions/workflows/ci.yml)
![C++17](https://img.shields.io/badge/C%2B%2B-17-blue)
![RKNN](https://img.shields.io/badge/RKNN-2.5.0-005CED)
![License](https://img.shields.io/badge/license-MIT-green)

*C++ deployment of the vehicle-counting pipeline on RK3588 NPU: RKNN backend, ByteTrack, MJPEG web monitor.*

YOLOv8n 单类检测 + ByteTrack 跟踪 + 穿线计数的 C++ 实现，部署于 RK3588 的 NPU。支持单路命令行批处理、单路网页监控与四路分屏，输入可为本地视频或 RTSP 流。

同一份代码在 PC 上用 ONNX Runtime 调试逻辑，在板端切换为 RKNN 后端，无需改动上层代码。

## 特性

- RKNN NPU 推理，四路并行，三核轮转绑定
- 自实现 ByteTrack（卡尔曼滤波 + 两阶段匈牙利关联）
- 穿线计数：叉积判边、投影判段、死区防抖、分方向统计
- 自实现 HTTP + MJPEG 服务，前端为原生 HTML/JS，无第三方依赖
- 支持 RTSP 输入与 rkmpp 硬件解码
- 检测头改造：INT8 量化下框中心偏移由 6.75 px 降至 0.03 px

## 性能

Orange Pi 5 Plus（RK3588，6G），INT8 模型，输入 640×640，CPU 调频设为 `performance`。

| 场景 | 指标 |
|---|---|
| 四路并行批处理 | 合计 71.2 fps（线性扩展 4.12×） |
| 单视频流水线峰值 | 120 fps（10 线程，三核饱和） |
| 四路网页版 | 69～81 fps，等于四路源帧率之和 |
| 单帧推理 | 36～53 ms（单核 20～24 fps） |

单帧耗时构成、延迟拆解与实时流测试见 [docs/性能数据.md](docs/性能数据.md)。

## 运行效果

网页监控界面，Orange Pi 5 Plus 实机运行：

<table>
  <tr>
    <td><img src="docs/screenshots/web-dashboard-highway.jpg" width="420"></td>
    <td><img src="docs/screenshots/web-dashboard-junction.jpg" width="420"></td>
  </tr>
  <tr>
    <td>test2 高速多车道：双线分向计数，18.0 fps，单帧 43.5 ms</td>
    <td>test3 立交桥：ROI 过滤与双线计数，17.2 fps，单帧 47.2 ms</td>
  </tr>
</table>

![test1 城区路口四线计数](docs/screenshots/web-dashboard-urban.jpg)

test1 城区路口：四条计数线（A/B/C/D），下方为过线缩略图记录。

## 环境

### 板端

| 项 | 版本 / 值 |
|---|---|
| 硬件 | Orange Pi 5 Plus（RK3588，6G + 64G） |
| 系统 | Ubuntu 22.04.5 LTS，内核 5.10.160-rockchip |
| 编译器 | g++ 11.4.0 |
| CMake | 3.22.1 |
| OpenCV | 4.5.4（`libopencv-dev`） |
| NPU 运行库 | librknnrt.so 2.5.0，驱动 0.9.6 |

### PC 端（调试与模型转换）

| 项 | 版本 |
|---|---|
| 系统 | Ubuntu（WSL2） |
| 编译器 | g++ 15.2.0 |
| CMake | 4.2.3 |
| OpenCV | 4.10.0 |
| ONNX Runtime | 1.31.0（`~/onnxruntime-linux-x64-1.31.0`） |
| 模型转换 | rknn-toolkit2 1.6.0（conda 环境 `rknn16`） |

## 构建

### PC 端（ONNX Runtime）

```bash
git clone https://github.com/ImJRong/multi-road-crossing-vehicle-count-cpp.git
cd multi-road-crossing-vehicle-count-cpp

cmake -B build -DCMAKE_BUILD_TYPE=Release -DORT_ROOT=$HOME/onnxruntime-linux-x64-1.31.0
cmake --build build -j
```

### 板端（RKNN）

板端无外网，代码从 PC 侧拷贝：

```bash
scp -r multi-road-crossing-vehicle-count-cpp/* orangepi@<板子IP>:~/code/

ssh orangepi@<板子IP>
cd ~/code
cmake -B build -DUSE_RKNN=ON -DRKNN_ROOT=/usr
cmake --build build -j
```

`configs/` 与 `data/videos/` 默认从源码目录解析；数据放在其他位置时用 `-DTRAFFIC_PROJECT_ROOT=<目录>` 指定。产物位于 `build/`，修改构建参数后重新执行 `cmake -B build ...` 即可，无需删除缓存。

可选：`-DUSE_MPP=ON -DMPP_ROOT=<mpp 目录>` 打开 RTSP 流的硬件解码，仅影响流输入，本地文件仍走 OpenCV。

CI 在 `ubuntu-latest` 上安装 `libopencv-dev` 与 `libonnxruntime-dev`，构建 PC 目标的全部可执行文件；RKNN 目标依赖板端 SDK，不在 CI 范围内。

## 运行

| 程序 | 用途 |
|---|---|
| `traffic_count` | 命令行批处理，处理完退出 |
| `traffic_web_single` | 单路网页监控，常驻 |
| `traffic_web_quad` | 四路分屏网页，常驻 |
| `rknn_probe` | 模型体检：张量形状、量化参数、实跑数值 |
| `multi_eval` | 多路批量评测，输出计数统计 |
| `pipeline_bench` | 流水线压测，支持模拟实时帧率 |

后三个仅在 `-DUSE_RKNN=ON` 时构建。

```bash
# 命令行：跑 test4 配置
./build/traffic_count test4

# 单路网页：默认 8080
./build/traffic_web_single 8080

# 四路分屏：默认 8081
./build/traffic_web_quad 8081
```

网页版启动后访问 `http://<板子IP>:8080`（四路为 8081），在页面中选择配置并点「开始」。后台常驻需用 `setsid`，`nohup ... &` 在非交互 SSH 会话中会被回收：

```bash
setsid ./build/traffic_web_quad 8081 >/dev/null 2>&1 &
pkill -f "[t]raffic_web_quad"
```

RTSP 输入、网页换源与推流侧配置见 [docs/视频推流操作手册.md](docs/视频推流操作手册.md)。

## 配置

每个监控点一份 `configs/testN.json`：

```json
{
  "video": "data/videos/test1.mp4",
  "max_frames": 0,
  "detect": { "imgsz": 640, "conf": 0.3, "iou": 0.3 },
  "track": { "buffer": 30, "high": 0.50, "low": 0.30, "new": 0.50, "match": 0.8 },
  "roi": [[983,90],[278,90],[278,540],[983,540]],
  "lines": [
    { "name": "A", "a": [390,140], "b": [695,140],
      "label_at": [406,130], "margin": 10, "count_dir": "neg" }
  ],
  "draw": { "box": true, "id": true, "line": true },
  "output": "none"
}
```

| 字段 | 说明 |
|---|---|
| `video` | 本地路径或 `rtsp://` 地址 |
| `max_frames` | 帧数上限，0 表示整段 |
| `detect.imgsz` / `conf` / `iou` | 输入尺寸、分数阈值、NMS IoU |
| `track` | 跟踪阈值，可省略，缺省为 0.45 / 0.30 / 0.45 / 0.8 / 30 |
| `roi` | 多边形区域，过滤框中心 |
| `lines` | 计数线：端点、标签位置、死区、计数方向 |
| `draw` | 绘制开关 |
| `output` | `save` / `show` / `none`；板端无显示器时不可用 `show` |

## 模块

| 文件 | 职责 |
|---|---|
| `src/main.cpp` | 命令行入口：配置 → ROI → 推理 → 跟踪 → 计数 → 绘制 |
| `src/web_main_single.cpp` / `web_main_quad.cpp` | 网页版会话管理，单路与四路 |
| `src/web_server.cpp` | POSIX socket HTTP 服务、MJPEG 推流、控制指令 |
| `src/rknn_detector.cpp` | RKNN 推理后端 |
| `src/detector.cpp` | ONNX Runtime 推理后端 |
| `src/tracker.cpp` / `kalman_track.hpp` | ByteTrack 两阶段关联 |
| `src/counter.cpp` | 穿线计数与死区判断 |
| `src/config.cpp` / `mini_json.hpp` | 配置解析 |
| `src/recorder.hpp` | 过线记录写 CSV |
| `src/detection.hpp` | 两个后端共用的检测框结构 |

推理后端以 `detector` 为界，切换后端只替换该实现，上层不变。

## 模型转换

流程：ONNX 删除末端 `Concat_3`（head3）→ 再删除 DFL 之后的 9 个坐标换算节点（head4）→ rknn-toolkit2 1.6.0 转 INT8。

head4 使模型直接输出 DFL 距离（0～15），RKNN 据此分配 0.047 的量化刻度；沿用坐标输出时刻度为 2.5，距离被压缩到 6 个台阶，框整体向左上偏移。完整推导与复现步骤见 [docs/模型转换.md](docs/模型转换.md) 与 [docs/head4_原理详解.md](docs/head4_原理详解.md)。

## 已知限制

- INT8 量化相对 FP32：mAP50 0.9426 → 0.9037，mAP50-95 0.7196 → 0.6125，损失集中在定位精度。
- 端口被占用时程序仍打印「服务已启动」，实际未监听；起服务前先 `pkill` 旧进程。
- 板端无显示器，`output` 设为 `show` 会因 GTK 初始化失败而退出。
- CPU 默认 `ondemand` 调频下为 15.6 fps，`performance` 下 20.6 fps，重启后需重设。
- 转弯车辆在计数线附近存在漏计，改用 head4 后轨迹断号下降 34.3%，其余成因未继续排查。

## 文档

- [docs/技术文档.md](docs/技术文档.md) — 设计推导与实测数据
- [docs/代码走读.md](docs/代码走读.md) — 逐文件逐函数说明
- [docs/head4_原理详解.md](docs/head4_原理详解.md) — 量化误差推导
- [docs/模型转换.md](docs/模型转换.md) — 转换配方与验证
- [docs/性能数据.md](docs/性能数据.md) — 耗时构成、吞吐、延迟
- [docs/实操手册.md](docs/实操手册.md) — 数据准备与参数标定
- [docs/视频推流操作手册.md](docs/视频推流操作手册.md) — RTSP 推流与换源

Python 原型与模型转换脚本见 [multi-road-crossing-vehicle-count](https://github.com/ImJRong/multi-road-crossing-vehicle-count)。

## 许可

[MIT](LICENSE)
