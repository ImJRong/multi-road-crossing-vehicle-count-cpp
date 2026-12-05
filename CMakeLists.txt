# =============================================================================
# 交通流计数 C++ 版 (PC 上调试 / RK3588 上跑, 同一份代码)
#
# 编译:  cmake -B build [-DUSE_RKNN=ON ...] && cmake --build build -j
# 运行:  ./build/traffic_count test4
#
# 两套推理后端, 用 USE_RKNN 开关切换:
#   默认（OFF）: ONNX Runtime, 在 PC 上跑, 用来调试逻辑
#   -DUSE_RKNN=ON: RKNN, 在板子上跑, 需要 librknnrt.so
#
# 这个文件里需要改的地方只有四处:
#   1. TRAFFIC_PROJECT_ROOT —— 配置和视频在哪个目录 (换机器才改)
#   2. ORT_ROOT / RKNN_ROOT —— 两个推理后端的路径
#   3. add_executable 下面的源码列表 —— 新增 .cpp 就加一行
#   4. 想再编一个程序 —— 照抄第 5 节那一段
# =============================================================================

cmake_minimum_required(VERSION 3.16)
project(traffic_count CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 没有指定编译类型时默认 Release.
# Debug 模式不做优化, 推理会慢好几倍.
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()


# ---- 1. 工程根目录 ---------------------------------------------------------
# 配置文件(configs/)和视频(data/videos/)都按这个根目录找.
# 默认取源码目录，换机器或把数据放在别处时用 -DTRAFFIC_PROJECT_ROOT=... 覆盖.
set(TRAFFIC_PROJECT_ROOT "${CMAKE_SOURCE_DIR}"
    CACHE PATH "工程根目录")


# ---- 2. 推理后端 -----------------------------------------------------------
# 默认用 ONNX Runtime（PC 上调试用）.
option(USE_RKNN "用 RKNN 推理（板子上用）" OFF)

# 视频流硬件解码（RK3588 的 rkvdec）。默认关，打开后只有 rtsp:// 这类
# 视频流会走它，本地 mp4 仍然走 OpenCV，行为完全不变。
#   cmake . -DUSE_RKNN=ON -DUSE_MPP=ON -DRKNN_ROOT=/usr -DMPP_ROOT=/home/orangepi/mpp/mpp-1.0.6
option(USE_MPP "视频流用 rkmpp 硬件解码（板子上用）" OFF)

# rkmpp: 源码目录下要有 inc/ 和 mpp/inc/，库文件 librockchip_mpp.so
set(MPP_ROOT "$ENV{HOME}/mpp/mpp-1.0.6" CACHE PATH "rockchip mpp 源码/构建目录")

find_package(OpenCV REQUIRED)

# ONNX Runtime: 优先使用 -DORT_ROOT 指定的解压目录，未指定时使用系统安装的 libonnxruntime-dev
if(NOT USE_RKNN)
  if(NOT DEFINED ORT_ROOT)
    set(ORT_ROOT "$ENV{HOME}/onnxruntime-linux-x64-1.31.0")
  endif()
  find_path(ORT_INCLUDE_DIR onnxruntime_cxx_api.h
    HINTS "${ORT_ROOT}/include" PATH_SUFFIXES onnxruntime)
  find_library(ORT_LIBRARY onnxruntime HINTS "${ORT_ROOT}/lib"
    PATH_SUFFIXES ${CMAKE_LIBRARY_ARCHITECTURE})
  if(NOT ORT_INCLUDE_DIR OR NOT ORT_LIBRARY)
    message(FATAL_ERROR
      "未找到 ONNX Runtime：用 -DORT_ROOT=<解压目录> 指定，或安装 libonnxruntime-dev")
  endif()
  get_filename_component(ORT_LIB_DIR "${ORT_LIBRARY}" DIRECTORY)
  message(STATUS "ONNX Runtime: ${ORT_LIBRARY}")
endif()

# RKNN 运行库: 板子的 SDK 里带的, 目录下要有 include/rknn_api.h 和 lib/librknnrt.so
set(RKNN_ROOT "$ENV{HOME}/rknn_runtime" CACHE PATH "librknnrt 所在目录")

# rknn_api.h 随仓库提供，置于 SDK 头文件之前，保证版本一致
set(RKNN_HEADER_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/rknn/include")


# ---- 3. 编译主程序 ---------------------------------------------------------
# 两个后端用不同的推理源文件, 但 main / config / counter / tracker 是共用的.
# 这就是把推理拆成一个类的价值: 换后端只换一个 .cpp.
if(USE_RKNN)
  message(STATUS "推理后端: RKNN (${RKNN_ROOT})")
  add_executable(traffic_count
    src/main.cpp
    src/config.cpp
    src/counter.cpp
    src/tracker.cpp
    src/rknn_detector.cpp     # RKNN 版: rknn_init / rknn_run / rknn_outputs_get
  )
  target_include_directories(traffic_count PRIVATE
    src
    "${RKNN_HEADER_DIR}"
    "${RKNN_ROOT}/include"
    ${OpenCV_INCLUDE_DIRS}
  )
  target_compile_definitions(traffic_count PRIVATE
    USE_RKNN
    TRAFFIC_PROJECT_ROOT="${TRAFFIC_PROJECT_ROOT}")
  target_link_libraries(traffic_count PRIVATE
    "${RKNN_ROOT}/lib/librknnrt.so"
    ${OpenCV_LIBS})
  set_target_properties(traffic_count PROPERTIES
    BUILD_RPATH "${RKNN_ROOT}/lib")
else()
  message(STATUS "推理后端: ONNX Runtime (${ORT_LIBRARY})")
  add_executable(traffic_count
    src/main.cpp        # 入口: 读配置、跑循环、画图
    src/config.cpp      # 解析 configs/*.json
    src/counter.cpp     # 穿线计数
    src/tracker.cpp     # 跟踪: 卡尔曼预测 + IoU 匹配发编号
    src/detector.cpp    # ONNX 推理 + 前后处理
  )
  target_include_directories(traffic_count PRIVATE
    src
    "${ORT_INCLUDE_DIR}"
    ${OpenCV_INCLUDE_DIRS}
  )
  target_compile_definitions(traffic_count PRIVATE
    TRAFFIC_PROJECT_ROOT="${TRAFFIC_PROJECT_ROOT}")
  target_link_libraries(traffic_count PRIVATE
    "${ORT_LIBRARY}"
    ${OpenCV_LIBS})
  set_target_properties(traffic_count PROPERTIES
    BUILD_RPATH "${ORT_LIB_DIR}")
endif()


# ---- 4. 编译方式 -----------------------------------------------------------
# PC 上（ONNX Runtime）:
#   cmake -B build && cmake --build build -j
#
# 板子上（RKNN）:
#   cmake -B build -DUSE_RKNN=ON -DRKNN_ROOT=/路径/到/rknn_runtime && cmake --build build -j
#
# 换过一次开关之后, 要重新执行 cmake 配置, 直接 build 不会重读本文件.

include(web.cmake)

# ---- 5. 以后要加第二个程序, 照抄这一段 -------------------------------------
#
# add_executable(bench
#   src/bench.cpp
#   src/detector.cpp
# )
# target_include_directories(bench PRIVATE src "${ORT_ROOT}/include" ${OpenCV_INCLUDE_DIRS})
# target_link_libraries(bench PRIVATE "${ORT_ROOT}/lib/libonnxruntime.so" ${OpenCV_LIBS})
# set_target_properties(bench PROPERTIES BUILD_RPATH "${ORT_ROOT}/lib")
#
# 全编:        make
# 只编一个:    make bench

# ---- 6. 模型体检工具 rknn_probe ----
# 换新模型时先用它验一遍, 别拿业务程序去猜.
# 用法: ./rknn_probe models/xxx.rknn data/videos/test1.mp4 200
# 判据: scores 的 ==zp(-128) 约 8340 = 正常; 8400 = 分数全 0, 模型坏了.
# 仅当 USE_RKNN=ON 时生成该目标.
if(USE_RKNN)
  add_executable(rknn_probe
    src/rknn_probe.cpp
  )
  target_include_directories(rknn_probe PRIVATE
    src
    "${RKNN_HEADER_DIR}"
    "${RKNN_ROOT}/include"
    ${OpenCV_INCLUDE_DIRS}
  )
  target_link_libraries(rknn_probe PRIVATE
    "${RKNN_ROOT}/lib/librknnrt.so"
    ${OpenCV_LIBS}
  )
  set_target_properties(rknn_probe PROPERTIES
    BUILD_RPATH "${RKNN_ROOT}/lib")
endif()

# ---- 7. 多路并行评测工具 multi_eval ----
# 批量评测模型：多线程同时跑多路视频，每个线程绑定不同的 NPU 核。
# 用法: ./multi_eval configs/test1.json configs/test2.json --frames 3600
if(USE_RKNN)
  add_executable(multi_eval
    src/multi_eval.cpp
    src/config.cpp
    src/counter.cpp
    src/tracker.cpp
    src/rknn_detector.cpp
  )
  target_include_directories(multi_eval PRIVATE
    src
    "${RKNN_HEADER_DIR}"
    "${RKNN_ROOT}/include"
    ${OpenCV_INCLUDE_DIRS}
  )
  target_compile_definitions(multi_eval PRIVATE
    USE_RKNN
    TRAFFIC_PROJECT_ROOT="${TRAFFIC_PROJECT_ROOT}")
  target_link_libraries(multi_eval PRIVATE
    "${RKNN_ROOT}/lib/librknnrt.so"
    ${OpenCV_LIBS})
  set_target_properties(multi_eval PROPERTIES
    BUILD_RPATH "${RKNN_ROOT}/lib")
endif()

# ---- 8. 流水线性能测试 pipeline_bench ----
# 并行推理 + 串行跟踪，用于测量两级流水的吞吐上限。
# 用法: ./pipeline_bench configs/test1.json --workers 3 --frames 1000
if(USE_RKNN)
  add_executable(pipeline_bench
    src/pipeline_bench.cpp
    src/config.cpp
    src/counter.cpp
    src/tracker.cpp
    src/rknn_detector.cpp
  )
  target_include_directories(pipeline_bench PRIVATE
    src
    "${RKNN_HEADER_DIR}"
    "${RKNN_ROOT}/include"
    ${OpenCV_INCLUDE_DIRS}
  )
  target_compile_definitions(pipeline_bench PRIVATE
    USE_RKNN
    TRAFFIC_PROJECT_ROOT="${TRAFFIC_PROJECT_ROOT}")
  target_link_libraries(pipeline_bench PRIVATE
    "${RKNN_ROOT}/lib/librknnrt.so"
    ${OpenCV_LIBS})
  set_target_properties(pipeline_bench PROPERTIES
    BUILD_RPATH "${RKNN_ROOT}/lib")
endif()
