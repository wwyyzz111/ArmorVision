#!/usr/bin/env bash
# ============================================================================
#  usb3_guard.sh —— 强制海康相机走 USB3 (speed=5000) 的守护脚本
#
#  背景:
#    USB3 是枚举时协商的。协商失败(线/口/供电/信号完整性)时相机自动退回 USB2
#    (480M), 之后不会自己恢复 —— 必须重新枚举(复位端口 hub / 重新插拔)。
#    Jetson Orin 上相机掉到 480M 时, 实际图像帧率被限在 ~24fps。
#
#  做法:
#    找 idVendor=2bdf 的相机 → 读 /sys/.../speed:
#      5000/10000 → 已经是 USB3, 直接返回
#      480 (USB2) → 复位它上面的那个 hub (unbind/bind), 等几秒重试
#    超过 MAX_TRIES 仍不行 → 退出码 2
#
#  用法 (需要 root, 因为要写 /sys):
#    sudo bash usb3_guard.sh                 # 只检查/修复
#    sudo bash usb3_guard.sh --check         # 同上
#    sudo bash usb3_guard.sh --armor_vision  # 确保 USB3 后启动 C++ armor_vision
#    sudo bash usb3_guard.sh --main          # 确保 USB3 后启动 Python main.py
#
#  环境变量:
#    CAM_VID=2bdf    MAX_TRIES=10    ARMOR_DIR=/home/jyu/ArmorVision
# ============================================================================

set -u

CAM_VID="${CAM_VID:-2bdf}"
MAX_TRIES="${MAX_TRIES:-10}"
ARMOR_DIR="${ARMOR_DIR:-/home/jyu/ArmorVision}"
STREAM_PORT="${STREAM_PORT:-8080}"
SERIAL_PORT="${SERIAL_PORT:-/dev/ttyTHS0}"
SERIAL_BAUD="${SERIAL_BAUD:-921600}"
CPP_ENGINE="${CPP_ENGINE:-best_cpp_768.engine}"

find_cam() {
    local d
    for d in /sys/bus/usb/devices/*/idVendor; do
        if [ "$(cat "$d" 2>/dev/null)" = "$CAM_VID" ]; then
            dirname "$d"
            return 0
        fi
    done
    return 1
}

print_status() {
    local p
    if p=$(find_cam); then
        echo "[usb3-guard] 相机 $p  speed=$(cat "$p/speed" 2>/dev/null)  version=$(cat "$p/version" 2>/dev/null)"
    else
        echo "[usb3-guard] 相机(mid $CAM_VID) 未枚举"
    fi
}

ensure_usb3() {
    local i p sp hub
    for ((i = 1; i <= MAX_TRIES; i++)); do
        if ! p=$(find_cam); then
            echo "[usb3-guard] 第 $i 次: 没找到相机, 等待 2s..."
            sleep 2
            continue
        fi
        sp=$(cat "$p/speed" 2>/dev/null || echo "?")
        if [ "$sp" = "5000" ] || [ "$sp" = "10000" ]; then
            echo "[usb3-guard] 第 $i 次: $p speed=$sp  ✓ USB3"
            return 0
        fi
        hub="${p%.*}"     # 2-1.4 -> 2-1 ; 1-2.4 -> 1-2
        echo "[usb3-guard] 第 $i 次: $p speed=$sp (USB2), 复位 hub $hub ..."
        echo "$hub" > /sys/bus/usb/drivers/usb/unbind 2>/dev/null || true
        sleep 1
        echo "$hub" > /sys/bus/usb/drivers/usb/bind 2>/dev/null || true
        sleep 3
    done
    echo "[usb3-guard] 尝试 $MAX_TRIES 次仍未回到 USB3 ✗"
    return 1
}

if [ "$(id -u)" != "0" ]; then
    echo "[usb3-guard] 需要 root 权限(写 /sys): sudo bash $0 ..." >&2
    exit 1
fi

if ! ensure_usb3; then
    print_status
    exit 2
fi
print_status

case "${1:-}" in
    ""|--check)
        exit 0
        ;;
    --armor_vision)
        shift
        cd "$ARMOR_DIR" || exit 1
        export MVCAM_COMMON_RUNENV=/opt/MVS/lib
        export LD_LIBRARY_PATH="/opt/MVS/lib/aarch64:/opt/MVS/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        echo "[usb3-guard] 启动 armor_vision (engine=$CPP_ENGINE, stream=$STREAM_PORT)"
        exec ./cpp/build/bin/armor_vision \
            --port "$SERIAL_PORT" \
            --baud "$SERIAL_BAUD" \
            --stream "$STREAM_PORT" \
            --engine "$CPP_ENGINE" "$@"
        ;;
    --main)
        shift
        cd "$ARMOR_DIR" || exit 1
        export MVCAM_COMMON_RUNENV=/opt/MVS/lib
        export LD_LIBRARY_PATH="/opt/MVS/lib/aarch64:/opt/MVS/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        echo "[usb3-guard] 启动 python main.py (stream=$STREAM_PORT)"
        exec python3 main.py --stream "$STREAM_PORT" "$@"
        ;;
    *)
        echo "用法: sudo bash $0 [--check|--armor_vision|--main]" >&2
        exit 1
        ;;
esac
