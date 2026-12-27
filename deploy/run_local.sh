#!/usr/bin/env bash
# ============================================================================
# run_local.sh —— 在 Jetson 上干净地运行 ~/ArmorVision（修复版）的启动脚本
#
# 背景：队友在板子上配置了 systemd 服务 armor_vision.service，
#       但它指向的是 ~/ArmorVision_gitee（旧目录，未含 PnP 单位修复），
#       且 Restart=always，会一直抢占相机、串口 /dev/ttyTHS0 和 8080 推流端口。
#       直接手动跑 ~/ArmorVision 会因相机/端口被占用而失败。
#
# 本脚本做的事：
#   1) 禁用并停止 armor_vision.service（先 disable 再 stop，防止 Restart 拉起）
#   2) 杀死所有残留的 armor_vision 进程
#   3) 确认相机/串口/8080 端口已释放
#   4) 在 ~/ArmorVision 根目录启动修复版
#
# 用法：bash deploy/run_local.sh [--foreground]
#   不带参数：后台运行，日志写到 ~/ArmorVision/cpp_run_local.log
#   --foreground：前台运行，Ctrl+C 退出（调试用）
# ============================================================================

set -u

SUDO_PASS="${SUDO_PASS:-000000}"          # Jetson 用户 jyu 的 sudo 密码，可 export SUDO_PASS 覆盖
WORKDIR="/home/jyu/ArmorVision"           # 修复版代码目录（不是 ArmorVision_gitee）
BIN="$WORKDIR/cpp/build/bin/armor_vision"
LOG="$WORKDIR/cpp_run_local.log"
SERVICE="armor_vision.service"

PORT="/dev/ttyTHS0"
BAUD="921600"
STREAM="8080"
ENGINE="best_cpp_768.engine"

echo "== [1/4] 禁用并停止 systemd 服务 $SERVICE =="
echo "$SUDO_PASS" | sudo -S systemctl disable "$SERVICE" 2>/dev/null
echo "$SUDO_PASS" | sudo -S systemctl stop "$SERVICE" 2>/dev/null

echo "== [2/4] 杀死残留 armor_vision 进程 =="
sudo pkill -9 -f armor_vision 2>/dev/null
sleep 1

echo "== [3/4] 确认相机/串口/端口已释放 =="
LEFT_PROC=$(pgrep -f armor_vision | wc -l)
PORT_BUSY=$(ss -tlnp 2>/dev/null | grep -c ":$STREAM")
if [ "$LEFT_PROC" -gt 0 ]; then
    echo "  [警告] 仍有 $LEFT_PROC 个 armor_vision 进程残留，请手动检查"
else
    echo "  [OK] 无残留进程"
fi
if [ "$PORT_BUSY" -gt 0 ]; then
    echo "  [警告] 端口 $STREAM 仍被占用："
    ss -tlnp 2>/dev/null | grep ":$STREAM"
else
    echo "  [OK] 端口 $STREAM 已释放"
fi

echo "== [4/4] 启动修复版 =="
if [ ! -x "$BIN" ]; then
    echo "  [错误] 找不到可执行文件 $BIN，请先编译：cd $WORKDIR/cpp/build && make -j4"
    exit 1
fi

cd "$WORKDIR" || exit 1

if [ "${1:-}" = "--foreground" ]; then
    echo "  前台运行（Ctrl+C 退出）..."
    "$BIN" --port "$PORT" --baud "$BAUD" --stream "$STREAM" --engine "$ENGINE"
else
    echo "  后台运行，日志: $LOG"
    setsid "$BIN" --port "$PORT" --baud "$BAUD" --stream "$STREAM" --engine "$ENGINE" \
        > "$LOG" 2>&1 < /dev/null &
    sleep 3
    echo "  推流地址: http://<jetson-ip>:$STREAM"
    echo "  查看日志: tail -f $LOG"
fi
