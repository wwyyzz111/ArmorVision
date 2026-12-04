#!/usr/bin/env bash
# Linux bash 输入 /home/RobotMaster/src/BMI088/calibrate_run.sh

PY=/usr/bin/python3
CAL=/home/RobotMaster/src/BMI088/calibrate.py
BIN=/home/RobotMaster/src/BMI088/capture.bin
CFG=/home/RobotMaster/src/BMI088/R_ref2vehicle_config.json
PORT=/dev/ttyACM0
SEC=5

[ -e "$PORT" ] || { echo "找不到串口 $PORT"; exit 1; }

stty -F "$PORT" 460800 cs8 -cstopb -parenb -crtscts clocal -hupcl raw
sleep 0.4
timeout "$SEC" cat "$PORT" > "$BIN" || true

T0=$(stat -c %Y "$CFG" 2>/dev/null || echo 0)
"$PY" "$CAL" "$BIN"
if [ "$(stat -c %Y "$CFG")" -gt "$T0" ]; then
    echo "标定成功, 配置已更新: $CFG"
else
    echo "标定失败, 配置无更新"
fi
