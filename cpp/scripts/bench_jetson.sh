#!/usr/bin/env bash
# ============================================================================
#  bench_jetson.sh —— ArmorVision 真机一键基准测试（Jetson Xavier NX / Orin）
#
#  用法（在仓库根目录）:
#     bash cpp/scripts/bench_jetson.sh            # 默认跑 GPU + CPU 预处理各 10s
#     DURATION=20 ENGINE=best_cpp_640.engine bash cpp/scripts/bench_jetson.sh
#
#  它会依次: 满频 -> 查 USB3 链路 -> 编译 -> 跑测(采集分项耗时) -> 汇总。
#  跑完后看 /tmp/armorvision_bench.log 里的 [FPS] 行，重点三个数:
#     [FPS] 主循环fps cam=相机实际送帧fps | loop 单帧墙钟ms ...
#  判读:
#     - cam < 29.x  → 相机/USB 链路瓶颈(不是程序算力)
#     - loop > 33ms → CPU 段还没压进帧预算(看 det/refine/pnp/draw 哪栏大)
#     - fps 稳定 ≈30 且 loop <33 → 达标
# ============================================================================
set -u
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO"

DURATION="${DURATION:-10}"
ENGINE="${ENGINE:-best_cpp_768.engine}"
ONNX="${ONNX:-best.onnx}"
BUILD_DIR="${BUILD_DIR:-build}"
LOG="${LOG:-/tmp/armorvision_bench.log}"
BIN="cpp/${BUILD_DIR}/bin/armor_vision"

: > "$LOG"
echo "仓库: $REPO" | tee -a "$LOG"

echo "== 1/5 满频 (nvpmodel -m 0 + jetson_clocks) ==" | tee -a "$LOG"
sudo nvpmodel -m 0 2>/dev/null || echo "  (无 nvpmodel, 跳过)" | tee -a "$LOG"
sudo jetson_clocks 2>/dev/null || echo "  (无 jetson_clocks, 跳过)" | tee -a "$LOG"

echo "== 2/5 USB3 链路 ==" | tee -a "$LOG"
lsusb -t 2>/dev/null | grep -i "5000M" || echo "  !! 未见 5000M(USB3), 可能降级 USB2 -> 帧率上不去" | tee -a "$LOG"

echo "== 3/5 编译 (Release + MVS SDK) ==" | tee -a "$LOG"
mkdir -p "cpp/${BUILD_DIR}"
( cd "cpp/${BUILD_DIR}" && cmake .. -DCMAKE_BUILD_TYPE=Release -DHAVE_MVS_SDK=ON && make -j"$(nproc)" ) 2>&1 | tail -5 | tee -a "$LOG"

[ -x "$BIN" ] || { echo "!! 编译产物不存在: $BIN" | tee -a "$LOG"; exit 1; }

echo "== 4/5 运行 (各 ${DURATION}s) ==" | tee -a "$LOG"
export MVCAM_COMMON_RUNENV=/opt/MVS/lib
export LD_LIBRARY_PATH="/opt/MVS/lib/aarch64:/opt/MVS/lib:${LD_LIBRARY_PATH:-}"

for MODE in gpu cpu; do
    EXTRA=""
    [ "$MODE" = cpu ] && EXTRA="--cpu-preprocess"
    echo "" | tee -a "$LOG"
    echo "---- 模式: $MODE (预处理 $([ "$MODE" = gpu ] && echo CUDA) $([ "$MODE" = cpu ] && echo CPU)) ----" | tee -a "$LOG"
    timeout "$DURATION" "$BIN" $EXTRA \
        --engine "$ENGINE" --onnx "$ONNX" --no-hud 2>&1 | tee -a "$LOG"
    echo "  (退出码 $?)" | tee -a "$LOG"
done

echo "== 5/5 汇总 ==" | tee -a "$LOG"
echo "--- 各 0.5s 窗口的 [FPS] 行 (最后 12 条) ---" | tee -a "$LOG"
grep -o "\[FPS\] [0-9.]* cam=[0-9.]* | loop [0-9.]*ms.*" "$LOG" | tail -12 | tee -a "$LOG"

echo "--- 平均帧率 / 单帧耗时 ---" | tee -a "$LOG"
awk '/^\[FPS\] /{n++; fps+=$2; split($0,a,"loop "); split(a[2],b,"ms"); loop+=b[1]} END{if(n) printf "  平均 fps=%.2f  平均 loop=%.2f ms (窗口数 %d)\n", fps/n, loop/n, n}' "$LOG" | tee -a "$LOG"

echo "" | tee -a "$LOG"
echo "完整日志: $LOG" | tee -a "$LOG"
