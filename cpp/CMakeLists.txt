cmake_minimum_required(VERSION 3.16)
project(ArmorVisionCPP LANGUAGES CXX CUDA)

# ============================================================================
#  ArmorVision C++ 移植 —— Jetson (aarch64) + TensorRT + OpenCV + Eigen
#  对应 Python 版本: ArmorVision/main.py + armorDetect.py + imu_serial.py
#
#  编译 (在 Jetson 板上):
#     mkdir build && cd build
#     cmake .. -DCMAKE_BUILD_TYPE=Release
#     make -j$(nproc)
#
#  交叉编译 (在 x86 主机上, 需 aarch64 工具链 + Jetson sysroot):
#     cmake .. -DCMAKE_TOOLCHAIN_FILE=../cmake/aarch64-toolchain.cmake \
#              -DJETSON_SYSROOT=/path/to/sysroot
# ============================================================================

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# CUDA 标准: C++17。CMake 3.16(Jetson 自带) 不支持 CUDA17 dialect，
# 改为显式传 -std=c++17 给 nvcc(CUDA 11 支持 C++17)。
# 架构: Xavier NX = Volta(sm_72); Orin NX/AGX Orin = Ampere(sm_87)。
# 默认同时编两个架构(sm_72 + sm_87), 同一份二进制 NX/Orin 都能跑(cubin 内嵌两份,
# 体积略大 ~1-2MB, 可忽略)。只想要一个架构时:
#   cmake .. -DCMAKE_CUDA_ARCHITECTURES=72   (仅 NX)
#   cmake .. -DCMAKE_CUDA_ARCHITECTURES=87   (仅 Orin)
if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "72;87" CACHE STRING "CUDA 架构: 72=Xavier NX Volta, 87=Orin Ampere")
endif()
set(_cuda_gencode "")
foreach(_arch ${CMAKE_CUDA_ARCHITECTURES})
    string(APPEND _cuda_gencode " -gencode arch=compute_${_arch},code=sm_${_arch}")
endforeach()
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -std=c++17${_cuda_gencode}")
message(STATUS "CUDA 架构: ${CMAKE_CUDA_ARCHITECTURES}")

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# ———— 编译选项：速度最大化 ————
# -O3 激进优化；-march=native 针对本机 CPU 指令集(AVX/NEON 自动启用)
# Jetson aarch64 上用 NEON；x86 上用 AVX2
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    # 注意: 这里不能用 -ffast-math —— 它会让 std::isfinite 被优化掉(假定无 NaN),
    # 而 PnP/refine/EKF 都靠 isfinite 拦异常解; -fno-math-errno 只去掉多余的 errno 分支,
    # 不影响 NaN/Inf 语义, 也不影响对拍一致性。
    add_compile_options(
        $<$<COMPILE_LANGUAGE:CXX>:-O3>
        $<$<COMPILE_LANGUAGE:CXX>:-funroll-loops>
        $<$<COMPILE_LANGUAGE:CXX>:-fno-math-errno>
    )
    if(NOT CMAKE_CROSSCOMPILING)
        add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-march=native>)
    endif()
endif()

if(MSVC)
    add_compile_options(/O2 /fp:fast /arch:AVX2)
endif()

# CUDA 编译选项
set(CMAKE_CUDA_FLAGS_RELEASE "-O3 --use_fast_math")

# ———— 依赖 ————
find_package(OpenCV REQUIRED COMPONENTS core imgproc calib3d videoio highgui)
find_package(Eigen3 REQUIRED NO_MODULE)

# TensorRT: 优先用环境变量 TRT_LIBPATH/TRT_INCPATH，否则找标准路径
if(DEFINED ENV{TRT_LIBPATH} AND DEFINED ENV{TRT_INCPATH})
    set(TENSORRT_INCLUDE_DIRS $ENV{TRT_INCPATH})
    set(TENSORRT_LIBRARIES nvinfer nvinfer_plugin)
    link_directories($ENV{TRT_LIBPATH})
    message(STATUS "TensorRT from env: $ENV{TRT_INCPATH}")
else()
    find_path(TENSORRT_INCLUDE_DIRS NvInfer.h
        PATHS /usr/include/aarch64-linux-gnu /usr/include/x86_64-linux-gnu
              /usr/local/tensorrt/include)
    find_library(TENSORRT_LIBRARIES nvinfer
        PATHS /usr/lib/aarch64-linux-gnu /usr/lib/x86_64-linux-gnu
              /usr/local/tensorrt/lib)
    find_library(TENSORRT_PLUGIN_LIBRARIES nvinfer_plugin
        PATHS /usr/lib/aarch64-linux-gnu /usr/lib/x86_64-linux-gnu
              /usr/local/tensorrt/lib)
    set(TENSORRT_LIBRARIES ${TENSORRT_LIBRARIES} ${TENSORRT_PLUGIN_LIBRARIES})
endif()

# ONNX parser 是单独的库 libnvonnxparser (TRT 8.5), 必须一起链接
find_library(TENSORRT_ONNX_LIBRARY nvonnxparser
    PATHS /usr/lib/aarch64-linux-gnu /usr/lib/x86_64-linux-gnu /usr/local/tensorrt/lib)
if(TENSORRT_ONNX_LIBRARY)
    list(APPEND TENSORRT_LIBRARIES ${TENSORRT_ONNX_LIBRARY})
endif()

if(NOT TENSORRT_INCLUDE_DIRS OR NOT TENSORRT_LIBRARIES)
    message(FATAL_ERROR
        "TensorRT 未找到。请设置环境变量:\n"
        "  export TRT_INCPATH=/path/to/TensorRT/include\n"
        "  export TRT_LIBPATH=/path/to/TensorRT/lib\n"
        "或在 Jetson 上: sudo apt install tensorrt")
endif()

# CUDA runtime (TensorRT 依赖)
if(CMAKE_VERSION VERSION_LESS 3.17)
    # CMake 3.16(Jetson 自带) 没有 CUDAToolkit 模块(3.17 才有)
    find_package(CUDA REQUIRED)
    set(CUDART_LIBRARY ${CUDA_CUDART_LIBRARY})
    set(CUDAToolkit_INCLUDE_DIRS ${CUDA_INCLUDE_DIRS})
    set(CUDAToolkit_VERSION ${CUDA_VERSION_STRING})
else()
    find_package(CUDAToolkit REQUIRED)
    set(CUDART_LIBRARY CUDA::cudart)
endif()

# ———— 海康 MVS SDK(可选，可加) ————
# 默认 OFF(任何机器都能编译，用 OpenCV 兜底)。
# 在有海康相机 + MVS SDK 的机器上，编译时开启:
#   cmake .. -DHAVE_MVS_SDK=ON          (SDK 装在 /opt/MVS 时)
#   cmake .. -DHAVE_MVS_SDK=ON -DMVS_SDK_DIR=/path/to/MVS   (其它路径)
option(HAVE_MVS_SDK "使用海康 MVS SDK (MV-CS016-10UC)" OFF)

if(HAVE_MVS_SDK)
    if(DEFINED ENV{MVS_SDK_DIR} AND NOT DEFINED MVS_SDK_DIR)
        set(MVS_SDK_DIR $ENV{MVS_SDK_DIR})
    endif()
    if(NOT DEFINED MVS_SDK_DIR OR MVS_SDK_DIR STREQUAL "")
        set(MVS_SDK_DIR "/opt/MVS")   # 默认安装路径
    endif()
    find_path(MVS_INCLUDE_DIR MvCameraControl.h
        PATHS ${MVS_SDK_DIR}
              ${MVS_SDK_DIR}/Development/Includes
              ${MVS_SDK_DIR}/include
              /opt/MVS/Development/Includes)
    find_library(MVS_LIBRARY MvCameraControl
        PATHS ${MVS_SDK_DIR}
              ${MVS_SDK_DIR}/lib
              ${MVS_SDK_DIR}/lib/64
              ${MVS_SDK_DIR}/lib/aarch64
              ${MVS_SDK_DIR}/lib/x86_64
              ${MVS_SDK_DIR}/Development/Libraries/linux_x64
              ${MVS_SDK_DIR}/Development/Libraries/linux_aarch64
              /opt/MVS/lib/64
              /opt/MVS/lib/aarch64)
    if(NOT MVS_INCLUDE_DIR OR NOT MVS_LIBRARY)
        message(FATAL_ERROR
            "HAVE_MVS_SDK=ON 但找不到 MVS SDK。请设置 MVS_SDK_DIR 或环境变量 MVS_SDK_DIR。")
    endif()
    message(STATUS "MVS SDK: ${MVS_INCLUDE_DIR} / ${MVS_LIBRARY}")
endif()

message(STATUS "OpenCV: ${OpenCV_VERSION}")
message(STATUS "Eigen3: ${EIGEN3_INCLUDE_DIR}")
message(STATUS "TensorRT: ${TENSORRT_INCLUDE_DIRS}")
message(STATUS "CUDA: ${CUDAToolkit_VERSION} (lib: ${CUDART_LIBRARY})")

# ———— 源文件 ————
set(SOURCES
    src/main.cpp
    src/serial.cpp
    src/detector.cpp
    src/preprocess.cu
    src/refine_gpu.cu
    src/solve_pnp.cpp
    src/refine.cpp
    src/thread_pool.cpp
    src/tracker.cpp
    src/aim.cpp
    src/camera.cpp
    src/stream.cpp
)

set(HEADERS
    include/common.h
    include/serial.h
    include/detector.h
    include/solve_pnp.h
    include/refine.h
    include/thread_pool.h
    include/tracker.h
    include/aim.h
    include/camera.h
    include/stream.h
)

add_executable(armor_vision ${SOURCES} ${HEADERS})

# 海康 MVS SDK(可选)
if(HAVE_MVS_SDK)
    target_compile_definitions(armor_vision PRIVATE HAVE_MVS_SDK)
    target_include_directories(armor_vision PRIVATE ${MVS_INCLUDE_DIR})
    target_link_libraries(armor_vision PRIVATE ${MVS_LIBRARY})
endif()

target_include_directories(armor_vision PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
    ${EIGEN3_INCLUDE_DIR}
    ${TENSORRT_INCLUDE_DIRS}
    ${CUDAToolkit_INCLUDE_DIRS}
)

target_link_libraries(armor_vision PRIVATE
    ${OpenCV_LIBS}
    Eigen3::Eigen
    ${TENSORRT_LIBRARIES}
    ${CUDART_LIBRARY}
    pthread
)

# 让可执行文件能找到模型/配置(与二进制同目录或源码目录)
set_target_properties(armor_vision PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

# 拷贝配置/模型到输出目录(可选)
add_custom_command(TARGET armor_vision POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${CMAKE_SOURCE_DIR}/config/params.json ${CMAKE_BINARY_DIR}/bin/params.json
    COMMENT "拷贝 params.json 到输出目录"
)
