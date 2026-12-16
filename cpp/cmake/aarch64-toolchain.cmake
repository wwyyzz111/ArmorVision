# aarch64-toolchain.cmake —— Jetson 交叉编译工具链模板
# 用法:
#   cmake .. -DCMAKE_TOOLCHAIN_FILE=../cmake/aarch64-toolchain.cmake \
#            -DJETSON_SYSROOT=/path/to/jetson/sysroot
#
# 注意: 需要先准备 aarch64 交叉编译器 + Jetson sysroot(从板子 rsync 出来)。

set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)

# 交叉编译器前缀(按你安装的 toolchain 修改)
set(CROSS_PREFIX "aarch64-linux-gnu")

set(CMAKE_C_COMPILER   ${CROSS_PREFIX}-gcc)
set(CMAKE_CXX_COMPILER ${CROSS_PREFIX}-g++)
set(CMAKE_CUDA_HOST_COMPILER ${CROSS_PREFIX}-g++)
set(CMAKE_CUDA_COMPILER nvcc)

# Jetson sysroot(必须)
set(JETSON_SYSROOT "/path/to/jetson/sysroot" CACHE PATH "Jetson sysroot path")

# 让 find_package 在 sysroot 里找库
set(CMAKE_SYSROOT ${JETSON_SYSROOT})
set(CMAKE_FIND_ROOT_PATH ${JETSON_SYSROOT})

# 只在 sysroot 里找，不找宿主机的库
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)

# 关掉 -march=native(交叉编译不能用本机 CPU 指令集)
set(CMAKE_CROSSCOMPILING TRUE)
