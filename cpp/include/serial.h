#pragma once
// ============================================================================
//  serial.h —— 串口收发(BMI088 四元数下行 + 角度增量上行)
//  对应 Python imu_serial.py
//
//  下行(主控->视觉): 5A A5 + 29B 帧, 四元数 wxyz 在 offset 9~24
//  上行(视觉->主控): A5 5A | fire | yaw_i16 | pitch_i16 | t_ms_u32 | CRC16 | 0D0A
// ============================================================================

#include "common.h"
#include <cstdint>
#include <array>
#include <vector>
#include <string>

namespace armor {

// CRC-16/CCITT-FALSE: 多项式 0x1021, 初值 0xFFFF, 不反射, 不异或
uint16_t crc16(const uint8_t* data, size_t len);
uint16_t crc16(const std::vector<uint8_t>& data);

// 组帧: 角度增量 + 双轴角加速度 + 双轴角速度 + fire 字节(0x01=锁定+建议射击)
// 返回完整 23 字节帧
//   帧布局: A5 5A | fire | yaw_i16 | pitch_i16 | yaw_accel_i16 | pitch_accel_i16
//            | yaw_omega_i16 | pitch_omega_i16 | t_ms_u32 | CRC16 | 0D 0A
std::vector<uint8_t> build_angle_command(double yaw_delta_rad, double pitch_delta_rad,
                                         double yaw_accel_rad_s2, double pitch_accel_rad_s2,
                                         double yaw_omega_rad_s, double pitch_omega_rad_s,
                                         uint32_t timestamp_ms, bool fire);

// 四元数帧解析结果
struct QuatFrame {
    bool valid = false;
    std::array<double, 4> q{};   // w,x,y,z
    uint8_t ref_id = 0;
    uint8_t flags = 0;
};

class ImuReceiver {
public:
    ImuReceiver() = default;
    ~ImuReceiver();

    // 打开串口。成功返回 true。
    bool open(const std::string& port, int baud);

    // 是否已打开
    bool available() const { return fd_ >= 0; }

    // 非阻塞读串口并解析，更新最新四元数缓存。每帧调用一次。
    void poll();

    // 读取最新四元数。无有效帧返回 valid=false 的帧。
    QuatFrame read_quaternion();

    // 数据是否新鲜(max_age_s 内有有效帧)
    bool is_fresh(double max_age_s = 0.1) const;

    // 姿态参考是否刚重建过(ref_id 变化)
    bool ref_id_changed();

    // 发送角度增量帧(含双轴角加速度 + 双轴角速度)
    bool send_angle_delta(double yaw_delta_rad, double pitch_delta_rad,
                          double yaw_accel_rad_s2, double pitch_accel_rad_s2,
                          double yaw_omega_rad_s, double pitch_omega_rad_s,
                          uint32_t timestamp_ms, bool fire);

    // 统计
    uint64_t good_frames() const { return good_frames_; }
    uint64_t bad_crc() const { return bad_crc_; }

private:
    int fd_ = -1;
    std::vector<uint8_t> rx_buf_;
    std::vector<uint8_t> chunk_;
    std::array<double, 4> latest_quat_{1,0,0,0};
    uint8_t latest_ref_id_ = 0;
    uint8_t latest_flags_ = 0;
    double last_rx_local_ = -1.0;   // 视觉本地接收时刻(单调时钟秒)
    uint8_t prev_ref_id_ = 0;
    bool has_prev_ref_ = false;
    uint64_t good_frames_ = 0;
    uint64_t bad_crc_ = 0;
};

// 单调时钟(秒)，对应 Python time.perf_counter
double monotonic_seconds();

} // namespace armor
