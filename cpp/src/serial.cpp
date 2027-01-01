// ============================================================================
//  serial.cpp —— 串口收发实现(Linux/Jetson, termios)
//  协议与 Python imu_serial.py 完全一致
// ============================================================================

#include "serial.h"

#include <cstdio>
#include <cstring>
#include <cerrno>
#include <cmath>
#include <algorithm>

#include <fcntl.h>
#include <unistd.h>
#include <termios.h>
#include <sys/ioctl.h>
#include <time.h>

namespace armor {

// ———— CRC-16/CCITT-FALSE ————
static const std::array<uint16_t, 256>& crc_table() {
    static std::array<uint16_t, 256> t;
    for (int i = 0; i < 256; ++i) {
        uint16_t c = static_cast<uint16_t>(i << 8);
        for (int k = 0; k < 8; ++k)
            c = (c & 0x8000) ? static_cast<uint16_t>((c << 1) ^ 0x1021)
                             : static_cast<uint16_t>(c << 1);
        t[i] = c;
    }
    return t;
}

uint16_t crc16(const uint8_t* data, size_t len) {
    uint16_t crc = 0xFFFF;
    const auto& T = crc_table();
    for (size_t i = 0; i < len; ++i)
        crc = static_cast<uint16_t>((crc << 8) ^ T[((crc >> 8) ^ data[i]) & 0xFF]);
    return crc;
}

uint16_t crc16(const std::vector<uint8_t>& data) {
    return crc16(data.data(), data.size());
}

// ———— 组帧(上行) ————
static constexpr uint8_t CMD_HEADER[] = {0xA5, 0x5A};
static constexpr uint8_t CMD_TAIL[] = {0x0D, 0x0A};
static constexpr double CMD_ANGLE_SCALE = 10000.0;
static constexpr double CMD_ACCEL_SCALE = 1000.0;   // 角加速度 rad/s^2 * 1000
static constexpr double CMD_OMEGA_SCALE = 1000.0;   // 角速度 rad/s * 1000

std::vector<uint8_t> build_angle_command(double yaw_delta_rad, double pitch_delta_rad,
                                         double yaw_accel_rad_s2, double pitch_accel_rad_s2,
                                         double yaw_omega_rad_s, double pitch_omega_rad_s,
                                         uint32_t timestamp_ms, bool fire) {
    int32_t yaw_scaled = static_cast<int32_t>(std::lround(yaw_delta_rad * CMD_ANGLE_SCALE));
    int32_t pitch_scaled = static_cast<int32_t>(std::lround(pitch_delta_rad * CMD_ANGLE_SCALE));
    int32_t yaw_a_scaled = static_cast<int32_t>(std::lround(yaw_accel_rad_s2 * CMD_ACCEL_SCALE));
    int32_t pitch_a_scaled = static_cast<int32_t>(std::lround(pitch_accel_rad_s2 * CMD_ACCEL_SCALE));
    int32_t yaw_w_scaled = static_cast<int32_t>(std::lround(yaw_omega_rad_s * CMD_OMEGA_SCALE));
    int32_t pitch_w_scaled = static_cast<int32_t>(std::lround(pitch_omega_rad_s * CMD_OMEGA_SCALE));
    if (yaw_scaled < -32768 || yaw_scaled > 32767 ||
        pitch_scaled < -32768 || pitch_scaled > 32767) {
        // 超出 int16 范围，直接钳位(而非抛异常)
        yaw_scaled = std::max(-32768, std::min(32767, yaw_scaled));
        pitch_scaled = std::max(-32768, std::min(32767, pitch_scaled));
    }
    yaw_a_scaled = std::max(-32768, std::min(32767, yaw_a_scaled));
    pitch_a_scaled = std::max(-32768, std::min(32767, pitch_a_scaled));
    yaw_w_scaled = std::max(-32768, std::min(32767, yaw_w_scaled));
    pitch_w_scaled = std::max(-32768, std::min(32767, pitch_w_scaled));

    std::vector<uint8_t> payload;
    payload.reserve(23);  // 帧头2 + fire1 + yaw2 + pitch2 + yaw_a2 + pitch_a2 + yaw_w2 + pitch_w2 + t_ms4 + crc2 + tail2
    payload.push_back(CMD_HEADER[0]);
    payload.push_back(CMD_HEADER[1]);
    payload.push_back(fire ? 0x01 : 0x00);
    // yaw int16 小端
    payload.push_back(static_cast<uint8_t>(yaw_scaled & 0xFF));
    payload.push_back(static_cast<uint8_t>((yaw_scaled >> 8) & 0xFF));
    // pitch int16 小端
    payload.push_back(static_cast<uint8_t>(pitch_scaled & 0xFF));
    payload.push_back(static_cast<uint8_t>((pitch_scaled >> 8) & 0xFF));
    // yaw 角加速度 int16 小端 (rad/s^2 * 1000)
    payload.push_back(static_cast<uint8_t>(yaw_a_scaled & 0xFF));
    payload.push_back(static_cast<uint8_t>((yaw_a_scaled >> 8) & 0xFF));
    // pitch 角加速度 int16 小端 (rad/s^2 * 1000)
    payload.push_back(static_cast<uint8_t>(pitch_a_scaled & 0xFF));
    payload.push_back(static_cast<uint8_t>((pitch_a_scaled >> 8) & 0xFF));
    // yaw 角速度 int16 小端 (rad/s * 1000)
    payload.push_back(static_cast<uint8_t>(yaw_w_scaled & 0xFF));
    payload.push_back(static_cast<uint8_t>((yaw_w_scaled >> 8) & 0xFF));
    // pitch 角速度 int16 小端 (rad/s * 1000)
    payload.push_back(static_cast<uint8_t>(pitch_w_scaled & 0xFF));
    payload.push_back(static_cast<uint8_t>((pitch_w_scaled >> 8) & 0xFF));
    // 时间戳 uint32 小端
    payload.push_back(static_cast<uint8_t>(timestamp_ms & 0xFF));
    payload.push_back(static_cast<uint8_t>((timestamp_ms >> 8) & 0xFF));
    payload.push_back(static_cast<uint8_t>((timestamp_ms >> 16) & 0xFF));
    payload.push_back(static_cast<uint8_t>((timestamp_ms >> 24) & 0xFF));

    uint16_t c = crc16(payload);
    payload.push_back(static_cast<uint8_t>(c & 0xFF));
    payload.push_back(static_cast<uint8_t>((c >> 8) & 0xFF));
    payload.push_back(CMD_TAIL[0]);
    payload.push_back(CMD_TAIL[1]);
    return payload;
}

// ———— 单调时钟 ————
double monotonic_seconds() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
}

// ———— ImuReceiver ————
static constexpr uint8_t FRAME_HEADER[] = {0x5A, 0xA5};
static constexpr size_t FRAME_LEN = 29;

ImuReceiver::~ImuReceiver() {
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
}

bool ImuReceiver::open(const std::string& port, int baud) {
    fd_ = ::open(port.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
    if (fd_ < 0) {
        std::fprintf(stderr, "[IMU] 打开 %s 失败: %s\n", port.c_str(), std::strerror(errno));
        return false;
    }

    struct termios tio;
    std::memset(&tio, 0, sizeof(tio));
    if (tcgetattr(fd_, &tio) != 0) {
        std::fprintf(stderr, "[IMU] tcgetattr 失败: %s\n", std::strerror(errno));
        ::close(fd_); fd_ = -1;
        return false;
    }

    // 和 pyserial 一样用 raw 模式: 必须关掉 ICRNL/INLCR/IGNCR/ISTRIP/INPCK/OPOST 等,
    // 否则输入里的 0x0D 会被翻译成 0x0A, 新帧布局尾部 0D 0A 被破坏, CRC 全失败。
    cfmakeraw(&tio);

    speed_t speed;
    switch (baud) {
        case 921600: speed = B921600; break;
        case 460800: speed = B460800; break;
        case 115200: speed = B115200; break;
#ifdef B256000
        case 256000: speed = B256000; break;
#endif
        case 230400: speed = B230400; break;
        default: speed = B921600; break;
    }
    cfsetispeed(&tio, speed);
    cfsetospeed(&tio, speed);

    // 8N1, 原始模式
    tio.c_cflag &= ~PARENB;
    tio.c_cflag &= ~CSTOPB;
    tio.c_cflag &= ~CSIZE;
    tio.c_cflag |= CS8;
    tio.c_cflag |= (CLOCAL | CREAD);
    tio.c_iflag &= ~(IXON | IXOFF | IXANY);
    tio.c_lflag &= ~(ICANON | ECHO | ECHOE | ISIG);
    tio.c_oflag &= ~OPOST;
    tio.c_cc[VMIN] = 0;
    tio.c_cc[VTIME] = 0;

    if (tcsetattr(fd_, TCSANOW, &tio) != 0) {
        std::fprintf(stderr, "[IMU] tcsetattr 失败: %s\n", std::strerror(errno));
        ::close(fd_); fd_ = -1;
        return false;
    }

    tcflush(fd_, TCIOFLUSH);
    std::fprintf(stderr, "[IMU] 已打开 %s @ %d 8N1\n", port.c_str(), baud);
    return true;
}

void ImuReceiver::poll() {
    if (fd_ < 0) return;

    int n;
    if (ioctl(fd_, FIONREAD, &n) != 0 || n <= 0) return;

    // 复用成员 chunk_, 避免每帧分配
    if (static_cast<int>(chunk_.size()) < n) chunk_.resize(static_cast<size_t>(n));
    ssize_t got = ::read(fd_, chunk_.data(), chunk_.size());
    if (got <= 0) return;
    rx_buf_.insert(rx_buf_.end(), chunk_.begin(), chunk_.begin() + got);

    // 帧尾搜索从尾部往前: 有新帧时直接命中, 避免从头线性查找
    while (rx_buf_.size() >= FRAME_LEN) {
        size_t start = 0;
        if (!rx_buf_.empty() && rx_buf_[0] != FRAME_HEADER[0]) {
            // 用 memchr 跳过垃圾字节
            const void* p = std::memchr(rx_buf_.data(), FRAME_HEADER[0], rx_buf_.size());
            if (!p) {
                if (rx_buf_.size() > 1) rx_buf_.erase(rx_buf_.begin(), rx_buf_.end() - 1);
                return;
            }
            start = static_cast<size_t>(static_cast<const uint8_t*>(p) - rx_buf_.data());
            if (start > 0) rx_buf_.erase(rx_buf_.begin(), rx_buf_.begin() + start);
        }
        if (rx_buf_[0] == FRAME_HEADER[0] && rx_buf_[1] != FRAME_HEADER[1]) {
            rx_buf_.erase(rx_buf_.begin());
            continue;
        }
        if (rx_buf_.size() < FRAME_LEN) return;

        // 两种帧布局(固件改过), 用帧尾是否为 0D 0A 区分:
        //   新: 5A A5 | seq | t_us(4) | q(16) | ref | flags | CRC16 | 0D 0A
        //       q=[7:23]  ref=[23]  flags=[24]  crc=[25:27] over [:25]
        //   旧: 5A A5 | 0x1018 | seq | t_us(4) | q(16) | ref | flags | CRC16
        //       q=[9:25]  ref=[25]  flags=[26]  crc=[27:29] over [:27]
        const bool is_new = (rx_buf_[27] == 0x0D && rx_buf_[28] == 0x0A);
        const size_t body_len = is_new ? 25 : 27;
        const size_t crc_off = is_new ? 25 : 27;
        uint16_t crc_rx = static_cast<uint16_t>(rx_buf_[crc_off] | (rx_buf_[crc_off + 1] << 8));
        uint16_t crc_calc = crc16(rx_buf_.data(), body_len);
        if (crc_rx != crc_calc) {
            bad_crc_++;
            rx_buf_.erase(rx_buf_.begin());
            continue;
        }

        // 解析四元数
        const size_t q_off = is_new ? 7 : 9;
        float fw, fx, fy, fz;
        std::memcpy(&fw, &rx_buf_[q_off], 4);
        std::memcpy(&fx, &rx_buf_[q_off + 4], 4);
        std::memcpy(&fy, &rx_buf_[q_off + 8], 4);
        std::memcpy(&fz, &rx_buf_[q_off + 12], 4);
        uint8_t ref_id = rx_buf_[is_new ? 23 : 25];
        uint8_t flags = rx_buf_[is_new ? 24 : 26];

        bool finite = std::isfinite(fw) && std::isfinite(fx) &&
                      std::isfinite(fy) && std::isfinite(fz);
        if ((flags & 0x01) && finite) {
            latest_quat_[0] = fw; latest_quat_[1] = fx;
            latest_quat_[2] = fy; latest_quat_[3] = fz;
            latest_flags_ = flags;
            latest_ref_id_ = ref_id;
            last_rx_local_ = monotonic_seconds();
        }
        good_frames_++;
        rx_buf_.erase(rx_buf_.begin(), rx_buf_.begin() + FRAME_LEN);
    }
}

QuatFrame ImuReceiver::read_quaternion() {
    poll();
    QuatFrame f;
    if (last_rx_local_ < 0.0) return f;  // 还没收到过有效帧
    f.valid = true;
    f.q = latest_quat_;
    f.ref_id = latest_ref_id_;
    f.flags = latest_flags_;
    return f;
}

bool ImuReceiver::is_fresh(double max_age_s) const {
    if (last_rx_local_ < 0.0) return false;
    return (monotonic_seconds() - last_rx_local_) < max_age_s;
}

bool ImuReceiver::ref_id_changed() {
    if (!has_prev_ref_) {
        prev_ref_id_ = latest_ref_id_;
        has_prev_ref_ = true;
        return false;
    }
    bool changed = latest_ref_id_ != prev_ref_id_;
    prev_ref_id_ = latest_ref_id_;
    return changed;
}

bool ImuReceiver::send_angle_delta(double yaw_delta_rad, double pitch_delta_rad,
                                   double yaw_accel_rad_s2, double pitch_accel_rad_s2,
                                   double yaw_omega_rad_s, double pitch_omega_rad_s,
                                   uint32_t timestamp_ms, bool fire) {
    if (fd_ < 0) return false;
    auto frame = build_angle_command(yaw_delta_rad, pitch_delta_rad,
                                     yaw_accel_rad_s2, pitch_accel_rad_s2,
                                     yaw_omega_rad_s, pitch_omega_rad_s,
                                     timestamp_ms, fire);
    ssize_t written = ::write(fd_, frame.data(), frame.size());
    return written == static_cast<ssize_t>(frame.size());
}

} // namespace armor
