// ============================================================================
//  main.cpp —— 主程序: 相机取流 -> YOLO Pose -> PnP -> EKF -> IMU补偿 -> 串口输出
//  对应 Python main.py 的 run() 主循环
// ============================================================================

#include "common.h"
#include "camera.h"
#include "stream.h"
#include "detector.h"
#include "solve_pnp.h"
#include "tracker.h"
#include "aim.h"
#include "refine.h"
#include "serial.h"
#include "thread_pool.h"
#include <cuda_runtime.h>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>

#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <unistd.h>
#include <string>
#include <atomic>
#include <deque>
#include <csignal>
#include <thread>
#include <chrono>
#include <fstream>
#include <sstream>
#include <cmath>
#include <mutex>
#include <condition_variable>
#include <algorithm>
#include <vector>
#include <map>
#include <sys/time.h>
#include <sched.h>
#include <pthread.h>

using namespace armor;

// SIGINT/SIGTERM 优雅退出: 让 main 循环退出 -> 析构 HikCamera 时关闭 MVS 相机
static std::atomic<bool> g_shutdown{false};
static void handle_signal(int) { g_shutdown.store(true); }

// ———— 配置(可被 config/params.json 覆盖) ————
struct AppConfig {
    std::string serial_port = "/dev/ttyCH9344USB0";  // Jetson 上 CH347 对应设备
    int serial_baud = 921600;   // C 板 IMU 串口当前波特率
    bool use_imu = true;
    double imu_fresh_max_age = 0.10;  // 对齐 Python IMU_FRESH_MAX_AGE_S=0.1, 过期即暂停观测避免飘

    std::string engine_path = "best.engine";
    std::string onnx_path = "best.onnx";
    std::string intrinsics_json = "src/Camera/distortionCoeffs_cameraMatrix_config.json";
    std::string extrinsic_json = "src/Camera/camera_imu_extrinsic.json";

    bool show = false;  // Jetson 上无显示时设为 false
    int stream_port = 0;  // >0 时启动 HTTP MJPEG 推流
    int max_frames = 0; // 0 = 无限

    // —— 性能/相机参数(2026-12 调优新增, 可在 params.json 里覆盖) ——
    double exposure_us = 11000.0;  // 曝光时间(真机实测 11ms; 曝光必须 < 帧周期)
    double gain_db = 14.0;
    int camera_fps = 30;           // 相机出帧上限(限速防 USB3 endpoint halt / device reset; 真实目标 30fps)
    int refine_mode = 1;           // 0=关, 1=开(默认)
    int stream_every = 3;          // 每 N 帧推一次流(0=每帧, 降低 CPU 编码负担)
    int stream_max_width = 640;    // 推流最大宽度(0=不缩放, 1440 原图推流, 用于 1440 录像)
    bool enable_hud = false;       // 每帧画 HUD/框线(默认关省 CPU, 调试用 --show 时再开)
    bool preprocess_gpu = true;    // true=GPU 预处理(CUDA kernel, 省 CPU); --cpu-preprocess 回退
    int refine_gpu = 0;            // 0/1: refine 的 4 路二值化+闭运算走 CUDA kernel(默认关, --refine-gpu 开)
    int threads = 0;               // CPU 段线程池大小; 0 = 自动(硬件并发数, NX 上 6)

    // —— 预测瞄准/弹道参数(步兵场景: 弹丸飞行时间 + 帧龄补偿) ——
    double bullet_v0_mps = 0.0;    // 弹丸初速 m/s; 0 = 关闭弹道/飞行时间补偿(只补帧龄与处理延迟)
    double gravity_mps2 = 9.80665;
    double latency_ms = 10.0;      // 除帧龄外的固定处理延迟(检测→下发)估计
    double drag_k = 0.0;           // 空气阻力系数(1/m), >0 时启用阻力下坠模型(>5m 建议 ~0.02)
    double target_lost_s = 0.25;   // 连续无观测超过该时间则停止开火(裁决器保持)
    double aim_lead_scale = 0.6;   // 目标未来位置提前量缩放: 1=完整弹丸飞行时间, 0=关闭外推
    // —— 角点时域滤波(抑制 YOLO 检测框帧间跳变) ——
    double corner_smooth_alpha = 0.5;  // 一阶低通系数 0~1; 越大越跟手(滤波弱), 越小越平滑(滤波强); 0=关
    double corner_jump_px = 30.0;      // 框中心位移超过该像素值视为新目标/误检, 不滤波直接重置
    // —— 切板平滑(一块板转到两块板时 matched_id 跳变导致的"抽一下") ——
    double aim_switch_slew_deg_s = 180.0;  // 切板时目标角限速(deg/s); 0=关闭切板平滑
    double aim_switch_thresh_deg = 25.0;   // 目标角相对平滑角突变超过该值(deg)判定为切板
    int    ekf_reset_every_n = 60;    // 每 N 帧主动 reset EKF(防慢变量 plate_dz/da 长期学歪); 0=关
    // ShooterGate (Tongji sp_vision_25 Shooter) settings
    bool shooter_auto_fire = true;
    double shooter_first_tolerance_deg = 3.0;
    double shooter_second_tolerance_deg = 2.0;
    double shooter_judge_distance_m = 2.0;
};

// 极简 JSON 读取(避免引入 jsoncpp 依赖，仅解析本工程需要的字段)
static std::string read_file(const std::string& path) {
    std::ifstream f(path);
    if (!f.good()) return "";
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static double json_get_number(const std::string& json, const std::string& key, double def) {
    size_t pos = json.find("\"" + key + "\"");
    if (pos == std::string::npos) return def;
    pos = json.find(':', pos);
    if (pos == std::string::npos) return def;
    pos++;
    while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\n')) pos++;
    char* end = nullptr;
    double v = std::strtod(json.c_str() + pos, &end);
    return (end != json.c_str() + pos) ? v : def;
}

// 从标定 json 加载内参
static bool load_intrinsics(const std::string& path, Mat3& K, std::array<double,5>& D) {
    std::string json = read_file(path);
    if (json.empty()) return false;

    // 解析 camera_matrix (3x3)
    // 极简解析: 找 "camera_matrix" 后面的 [[...],[...],[...]]
    size_t pos = json.find("camera_matrix");
    if (pos == std::string::npos) return false;
    // JSON 里常见 "camera_matrix": [\n    [a,b,c], ...] 这种带换行的写法,
    // 所以只找第一个 '[' (原来的 "[[" 假设没有空白, 会加载失败)
    pos = json.find("[", pos);
    if (pos == std::string::npos) return false;

    double vals[9];
    int idx = 0;
    // 用 sscanf 解析连续数字
    const char* p = json.c_str() + pos;
    while (idx < 9 && *p) {
        // 跳过非数字/非负号字符
        while (*p && !(*p == '-' || *p == '+' || (*p >= '0' && *p <= '9'))) p++;
        if (!*p) break;
        char* end = nullptr;
        vals[idx++] = std::strtod(p, &end);
        p = end;
    }
    if (idx < 9) return false;
    K << vals[0], vals[1], vals[2],
         vals[3], vals[4], vals[5],
         vals[6], vals[7], vals[8];

    // 解析 distortion_coeffs (5 个)
    pos = json.find("distortion_coeffs");
    if (pos != std::string::npos) {
        const char* pd = json.c_str() + pos;
        int d = 0;
        while (d < 5 && *pd) {
            while (*pd && !(*pd == '-' || *pd == '+' || (*pd >= '0' && *pd <= '9'))) pd++;
            if (!*pd) break;
            char* end = nullptr;
            D[d++] = std::strtod(pd, &end);
            pd = end;
        }
    }
    return true;
}

// 从外参 json 加载 R_cam2chip / t_cam2chip
static bool load_extrinsic(const std::string& path, Mat3& R, Vec3& t) {
    std::string json = read_file(path);
    if (json.empty()) return false;

    size_t pos = json.find("\"R_camera_to_gimbal\"");
    if (pos == std::string::npos) return false;
    // JSON 里 R 数组带换行缩进(和 camera_matrix 一样), 只找第一个 '['
    // (原来的 "[[" 假设两个括号紧挨, 会加载失败 -> has_extrinsic=false -> 不出 track)
    pos = json.find("[", pos);
    if (pos == std::string::npos) return false;

    double vals[9];
    int idx = 0;
    const char* p = json.c_str() + pos;
    while (idx < 9 && *p) {
        while (*p && !(*p == '-' || *p == '+' || (*p >= '0' && *p <= '9'))) p++;
        if (!*p) break;
        char* end = nullptr;
        vals[idx++] = std::strtod(p, &end);
        p = end;
    }
    if (idx < 9) return false;
    R << vals[0], vals[1], vals[2],
         vals[3], vals[4], vals[5],
         vals[6], vals[7], vals[8];

    // t_camera_to_gimbal_m
    pos = json.find("\"t_camera_to_gimbal_m\"");
    if (pos == std::string::npos) return false;
    const char* pt = json.c_str() + pos;
    double tv[3];
    int ti = 0;
    while (ti < 3 && *pt) {
        while (*pt && !(*pt == '-' || *pt == '+' || (*pt >= '0' && *pt <= '9'))) pt++;
        if (!*pt) break;
        char* end = nullptr;
        tv[ti++] = std::strtod(pt, &end);
        pt = end;
    }
    if (ti < 3) return false;
    t = Vec3(tv[0], tv[1], tv[2]);
    return true;
}

int main(int argc, char** argv) {
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    // CPU 频率拉满: Jetson NX 默认 nvpmodel 20W_6CORE 把 6 核锁在 1.42GHz,
    // 但硬件支持 1.9GHz。写 scaling_max_freq(cpu0..N) 到 cpuinfo_max_freq 后
    // 实测主循环 loop 10.4ms -> 7.3ms(refine 3.7 -> 2.6ms), 90fps 余量更足。
    // CPU 段(refine/pnp/boxes)整体提速 ~30%。需要 root(写 sysfs); 失败静默跳过。
    {
        const int ncpu = (int)sysconf(_SC_NPROCESSORS_ONLN);
        for (int c = 0; c < ncpu; ++c) {
            char maxp[128], curp[128];
            std::snprintf(maxp, sizeof(maxp),
                          "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", c);
            std::snprintf(curp, sizeof(curp),
                          "/sys/devices/system/cpu/cpu%d/cpufreq/scaling_max_freq", c);
            std::FILE* f = std::fopen(maxp, "r");
            if (!f) continue;
            char buf[32] = {0};
            if (!std::fgets(buf, sizeof(buf), f)) { std::fclose(f); continue; }
            std::fclose(f);
            std::FILE* g = std::fopen(curp, "w");
            if (!g) continue;
            std::fputs(buf, g);
            std::fclose(g);
        }
    }

    AppConfig cfg;

    // 先读 params.json 覆盖(可选字段), 再解析命令行 -> 命令行优先级更高
    {
        std::string pj = read_file("cpp/config/params.json");
        if (pj.empty()) pj = read_file("config/params.json");
        if (!pj.empty()) {
            double v;
            v = json_get_number(pj, "exposure_us", -1);
            if (v > 0) cfg.exposure_us = v;
            v = json_get_number(pj, "gain_db", -1);
            if (v >= 0) cfg.gain_db = v;
            v = json_get_number(pj, "camera_fps", -1);
            if (v > 0) cfg.camera_fps = static_cast<int>(v);
            v = json_get_number(pj, "refine_mode", -1);
            if (v >= 0) cfg.refine_mode = static_cast<int>(v);
            v = json_get_number(pj, "stream_every", -1);
            if (v >= 0) cfg.stream_every = static_cast<int>(v);
            v = json_get_number(pj, "stream_max_width", -1);
            if (v >= 0) cfg.stream_max_width = static_cast<int>(v);
            v = json_get_number(pj, "enable_hud", -1);
            if (v >= 0) cfg.enable_hud = (v != 0);
            v = json_get_number(pj, "preprocess_gpu", -1);
            if (v >= 0) cfg.preprocess_gpu = (v != 0);
            v = json_get_number(pj, "refine_gpu", -1);
            if (v >= 0) cfg.refine_gpu = (v != 0) ? 1 : 0;
            v = json_get_number(pj, "threads", -1);
            if (v >= 0) cfg.threads = static_cast<int>(v);
            v = json_get_number(pj, "imu_fresh_max_age", -1);
            if (v > 0) cfg.imu_fresh_max_age = v;
            // —— 预测瞄准/弹道(可被 params.json 覆盖, 命令行优先级更高) ——
            v = json_get_number(pj, "bullet_v0_mps", -1);
            if (v >= 0) cfg.bullet_v0_mps = v;
            v = json_get_number(pj, "gravity_mps2", -1);
            if (v > 0) cfg.gravity_mps2 = v;
            v = json_get_number(pj, "aim_lead_scale", -1);
            if (v >= 0) cfg.aim_lead_scale = v;
            v = json_get_number(pj, "latency_ms", -1);
            if (v >= 0) cfg.latency_ms = v;
            v = json_get_number(pj, "drag_k", -1);
            if (v >= 0) cfg.drag_k = v;
            v = json_get_number(pj, "target_lost_s", -1);
            if (v > 0) cfg.target_lost_s = v;
            v = json_get_number(pj, "corner_smooth_alpha", -1);
            if (v >= 0) cfg.corner_smooth_alpha = v;
            v = json_get_number(pj, "corner_jump_px", -1);
            if (v > 0) cfg.corner_jump_px = v;
            v = json_get_number(pj, "aim_switch_slew_deg_s", -1);
            if (v >= 0) cfg.aim_switch_slew_deg_s = v;
            v = json_get_number(pj, "aim_switch_thresh_deg", -1);
            if (v > 0) cfg.aim_switch_thresh_deg = v;
            v = json_get_number(pj, "ekf_reset_every_n", -1);
            if (v >= 0) cfg.ekf_reset_every_n = static_cast<int>(v);
            v = json_get_number(pj, "shooter_auto_fire", -1);
            if (v >= 0) cfg.shooter_auto_fire = (v != 0);
            v = json_get_number(pj, "shooter_first_tolerance_deg", -1);
            if (v > 0) cfg.shooter_first_tolerance_deg = v;
            v = json_get_number(pj, "shooter_second_tolerance_deg", -1);
            if (v > 0) cfg.shooter_second_tolerance_deg = v;
            v = json_get_number(pj, "shooter_judge_distance_m", -1);
            if (v > 0) cfg.shooter_judge_distance_m = v;
        }
    }

    // 简单参数解析
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--port" && i + 1 < argc) cfg.serial_port = argv[++i];
        else if (a == "--baud" && i + 1 < argc) cfg.serial_baud = std::atoi(argv[++i]);
        else if (a == "--no-imu") cfg.use_imu = false;
        else if (a == "--show") cfg.show = true;
        else if (a == "--engine" && i + 1 < argc) cfg.engine_path = argv[++i];
        else if (a == "--onnx" && i + 1 < argc) cfg.onnx_path = argv[++i];
        else if (a == "--max-frames" && i + 1 < argc) cfg.max_frames = std::atoi(argv[++i]);
        else if (a == "--stream" && i + 1 < argc) cfg.stream_port = std::atoi(argv[++i]);
        else if (a == "--fps" && i + 1 < argc) cfg.camera_fps = std::atoi(argv[++i]);
        else if (a == "--exposure" && i + 1 < argc) cfg.exposure_us = std::atof(argv[++i]);
        else if (a == "--gain" && i + 1 < argc) cfg.gain_db = std::atof(argv[++i]);
        else if (a == "--no-refine") cfg.refine_mode = 0;
        else if (a == "--no-hud") cfg.enable_hud = false;
        else if (a == "--cpu-preprocess") cfg.preprocess_gpu = false;
        else if (a == "--refine-gpu") cfg.refine_gpu = 1;
        else if (a == "--threads" && i + 1 < argc) cfg.threads = std::atoi(argv[++i]);
        else if (a == "--stream-every" && i + 1 < argc) cfg.stream_every = std::atoi(argv[++i]);
        else if (a == "--stream-max-width" && i + 1 < argc) cfg.stream_max_width = std::atoi(argv[++i]);
        else if (a == "--v0" && i + 1 < argc) cfg.bullet_v0_mps = std::atof(argv[++i]);
        else if (a == "--latency-ms" && i + 1 < argc) cfg.latency_ms = std::atof(argv[++i]);
        else if (a == "--drag-k" && i + 1 < argc) cfg.drag_k = std::atof(argv[++i]);
    }

    // 1. 加载内参
    Mat3 K;
    std::array<double, 5> D{0,0,0,0,0};
    if (load_intrinsics(cfg.intrinsics_json, K, D)) {
        Intrinsics::set(K, D);
        std::fprintf(stderr, "[内参] 已加载 f=%.2f\n", K(0,0));
    } else {
        std::fprintf(stderr, "[内参] !!! 加载失败 %s，使用默认\n", cfg.intrinsics_json.c_str());
    }

    // 2. 加载外参
    Mat3 R_cam2chip = Mat3::Identity();
    Vec3 t_cam2chip = Vec3::Zero();
    bool has_extrinsic = load_extrinsic(cfg.extrinsic_json, R_cam2chip, t_cam2chip);
    if (has_extrinsic) {
        Extrinsic::set(R_cam2chip, t_cam2chip);
        std::fprintf(stderr, "[外参] 已加载 t=%g %g %g m\n",
                     t_cam2chip[0], t_cam2chip[1], t_cam2chip[2]);
    }

    // 3. 检测器(TensorRT)
    Detector detector;
    Detector::Config dcfg;
    dcfg.engine_path = cfg.engine_path;
    dcfg.onnx_path = cfg.onnx_path;
    dcfg.preprocess_gpu = cfg.preprocess_gpu;
    if (!detector.init(dcfg)) {
        std::fprintf(stderr, "[FATAL] 检测器初始化失败\n");
        return 1;
    }
    detector.warmup();

    // 3.5 CPU 段线程池(6 核吃满: refine 按框/按通道并行 + PnP 181 朝向分段并行)
    // 推流开时 auto 线程池自动留 1 核: 编码线程(JPEG 14~16ms/帧)绑在最后一个核+ nice19,
    // 主循环+worker 用剩下的核; 实测 1440 推流下主循环 84.5fps(不留核只有 ~50fps)。
    int pool_threads = cfg.threads;
    if (pool_threads <= 0 && cfg.stream_port > 0) {
        const int ncpu = (int)std::thread::hardware_concurrency();
        if (ncpu > 2) pool_threads = ncpu - 1;
    }
    ThreadPool pool(pool_threads);
    if (cfg.refine_gpu) refine_set_gpu_enabled(true);
    std::fprintf(stderr, "[pool] CPU 线程池 %d 线程 | refine GPU %s\n",
                 pool.threads(), cfg.refine_gpu ? "on" : "off");

    // 4. 跟踪器
    ArmorTracker tracker;
    ShooterGate shooter_gate(cfg.shooter_first_tolerance_deg,
                            cfg.shooter_second_tolerance_deg,
                            cfg.shooter_judge_distance_m);

    // 5. 串口(IMU)
    ImuReceiver imu;
    bool imu_ok = false;
    if (cfg.use_imu) {
        imu_ok = imu.open(cfg.serial_port, cfg.serial_baud);
    }

    // 6. 相机(海康 MV-CS016-10UC, 有 MVS SDK 用 SDK, 否则 OpenCV 兜底)
    CameraParams cam_params;
    cam_params.exposure_us = cfg.exposure_us;
    cam_params.gain_db = cfg.gain_db;
    cam_params.target_fps = cfg.camera_fps;
    HikCamera camera(cam_params);
    if (!camera.open()) {
        std::fprintf(stderr, "[FATAL] 相机打开失败\n");
        return 1;
    }

    std::fprintf(stderr, "[init] 视觉管线就绪\n");
    std::fprintf(stderr, "[cfg] %dx%d @ %dfps 曝光 %.0fus 增益 %.1fdb | 引擎 %s | 预处理 %s | HUD %s | 推流 %s | refine %s%s | 并行 %s\n",
        cam_params.width, cam_params.height, cam_params.target_fps,
        cam_params.exposure_us, cam_params.gain_db, cfg.engine_path.c_str(),
        cfg.preprocess_gpu ? "GPU" : "CPU",
        cfg.enable_hud ? "on" : "off",
        cfg.stream_port > 0 ? "on" : "off",
        cfg.refine_mode >= 1 ? "on" : "off",
        cfg.refine_gpu ? "+CUDA" : "",
        cfg.threads > 0 ? "explicit" : "auto");

    // 6.5 HTTP MJPEG 推流(可选)
    StreamServer stream;
    if (cfg.stream_port > 0) {
        if (stream.start(cfg.stream_port, cfg.stream_max_width)) {
            std::fprintf(stderr, "[stream] http://0.0.0.0:%d/  (/stream)\n", cfg.stream_port);
        } else {
            std::fprintf(stderr, "[stream] 启动失败: 端口 %d 可能被占\n", cfg.stream_port);
        }
    }

    // 7. 主循环
    // ==========================================================================
    //  7. 取流线程 + 主处理循环
    //
    //  优化要点(2026-12, Jetson Xavier NX 80fps):
    //   - 相机阻塞取帧 + 像素转换放到独立线程, 主线程永远只处理"最新一帧";
    //     队列只留 1 个槽(旧帧覆盖), 避免排队导致延迟累积
    //   - 检测(TensorRT) -> refine/PnP -> EKF -> aim 每步打点, 0.5s 输出一次
    //     ms 级耗时分解, 便于在真机继续定位瓶颈
    //   - 推流降到每 stream_every 帧一帧(默认 3), HUD 可按需关闭
    // ==========================================================================
    double program_start = monotonic_seconds();

    struct FramePacket {
        cv::Mat frame;
        double timestamp = 0.0;
        int slot = -1;             // 位于哪个 pinned 槽(检测器在用则不可覆盖)
    };
    // 双槽 pinned host 内存: 取流线程把相机 → pinned 直接转换/拷贝(零额外中转),
    // 检测器 submit_raw 直接从 pinned H2D(零拷贝), 主线程 refine/EKF 也直接读它。
    // 某槽在"检测器 H2D 未完成"前不可被取流线程改写: 主循环提交/收回时打标记。
    unsigned char* pin_buf[2] = {nullptr, nullptr};
    const int pin_w = cam_params.width, pin_h = cam_params.height;
    const size_t pin_bytes = (size_t)pin_w * pin_h * 3;
    bool pin_ok = false;
    {
        if (cudaMallocHost(reinterpret_cast<void**>(&pin_buf[0]), pin_bytes) == cudaSuccess &&
            cudaMallocHost(reinterpret_cast<void**>(&pin_buf[1]), pin_bytes) == cudaSuccess) {
            pin_ok = true;
        } else {
            if (pin_buf[0]) { cudaFreeHost(pin_buf[0]); pin_buf[0] = nullptr; }
            if (pin_buf[1]) { cudaFreeHost(pin_buf[1]); pin_buf[1] = nullptr; }
            std::fprintf(stderr, "[mem] pinned 双槽分配失败, 回退 cv::Mat 拷贝路径\n");
        }
    }
    std::mutex cap_mtx;
    std::condition_variable cap_cv;
    FramePacket cap_latest;
    uint64_t cap_seq = 0;          // 每取到一帧 +1
    uint64_t cap_done = 0;         // 取流线程已取到的总帧数
    std::atomic<bool> cap_stop{false};
    // 槽占用标记: 取流线程写槽前必须等 !slot_busy[s]; 主循环在 submit_raw 后置忙,
    // collect_ready 收回(或同步回退)后置闲。
    std::atomic<bool> slot_busy[2] = {{false}, {false}};

    // ===== TensorRT 异步流水(2026-12 新增; 不碰曝光/帧率锁) =====
    //   submit 一帧后 GPU 在后台算, 主循环立刻用"上一帧的检测框"跑 refine/PnP/EKF/瞄准,
    //   单帧墙钟 ≈ max(推理, CPU 段) 而不是 推理 + CPU 段。
    //   槽位 det_result = 已 collect 出来、留给下一轮 refine 用的检测框(主循环私有, 不用锁)。
    std::vector<BoxWithCorners> det_result;
    bool det_result_valid = false;        // det_result 里有待 refine 的框
    bool det_inflight = false;            // 只有主循环读写: 已 submit、尚未 collect
    // 每帧从"提交"到"被收走"的墙钟(≈ max(推理, 本轮 CPU 段)), 0.5s 窗口平均 -> prof.detect
    std::deque<float> det_q;      // 每帧 det 墙钟 ms(提交→收回), 仅观测用
    std::chrono::steady_clock::time_point det_submit_t;   // 上次 submit 的 tick

    // ===== 角点时域滤波(抑制 YOLO 检测框帧间跳变, 在 PnP 之前对图像角点做低通) =====
    // 用 box 中心最近邻把前后帧同一块板关联起来, 对 4 个角点做一阶低通:
    //   smoothed = alpha * new + (1-alpha) * prev
    // 每帧滤波后刷新 prev 状态; 中心位移超过 corner_jump_px 视为新目标, 直接重置不过滤。
    struct CornerTrack {
        double cx = 0.0, cy = 0.0;               // 上一帧 box 中心(像素)
        std::array<cv::Point2f, 4> corners;      // 上一帧滤波后的角点
        bool valid = false;
    };
    std::vector<CornerTrack> corner_tracks;      // 上一帧各目标的角点状态

    std::thread capture_thread([&] {
        int next_slot = 0;
        while (!g_shutdown.load() && !cap_stop.load()) {
            cv::Mat raw;
            double ts = 0.0;
            if (!camera.read(raw, ts) || raw.empty()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                continue;
            }
            if (pin_ok) {
                // 挑一个当前不被检测器占用的槽; 两个都占用 = GPU 正在用上一帧, 丢弃本帧(不掉链)
                int slot = -1;
                for (int k = 0; k < 2; ++k) {
                    int c = (next_slot + k) & 1;
                    if (!slot_busy[c].load(std::memory_order_acquire)) { slot = c; break; }
                }
                if (slot < 0) { ++cap_done; continue; }
                // 相机输出(BGR) -> pinned 直拷(1 次 memcpy, 之后整条链路直接读它)
                if (raw.cols != pin_w || raw.rows != pin_h) {
                    cv::Mat tmp;
                    cv::resize(raw, tmp, cv::Size(pin_w, pin_h));
                    const int step = pin_w * 3;
                    for (int y = 0; y < pin_h; ++y)
                        std::memcpy(pin_buf[slot] + (size_t)y * step, tmp.ptr(y), step);
                } else {
                    const int step = pin_w * 3;
                    const size_t copy_bytes = (size_t)raw.cols * 3;
                    for (int y = 0; y < pin_h; ++y)
                        std::memcpy(pin_buf[slot] + (size_t)y * step, raw.ptr(y), copy_bytes);
                }
                next_slot = slot ^ 1;
                {
                    std::lock_guard<std::mutex> lk(cap_mtx);
                    cap_latest.frame = cv::Mat(pin_h, pin_w, CV_8UC3, pin_buf[slot],
                                               (size_t)pin_w * 3);
                    cap_latest.timestamp = ts;
                    cap_latest.slot = slot;
                    ++cap_seq;
                    ++cap_done;
                }
                cap_cv.notify_one();
            } else {
                {
                    std::lock_guard<std::mutex> lk(cap_mtx);
                    // raw 只是指向 camera 内部缓冲的 Mat 头, 取流线程下一次 read 会覆盖它,
                    // 而主线程拿到的帧要跨线程使用到检测结束, 所以这里必须深拷贝一次。
                    cap_latest.frame = raw.clone();
                    cap_latest.timestamp = ts;
                    cap_latest.slot = -1;
                    ++cap_seq;
                    ++cap_done;
                }
                cap_cv.notify_one();
            }
        }
    });

    // 用于角度增量
    std::array<double, 4> latest_quat{1, 0, 0, 0};
    bool has_quat = false;
    double prev_yaw_delta = 0.0, prev_pitch_delta = 0.0;
    double prev_delta_time = -1.0;
    // yaw/pitch 角加速度(rad/s^2) = 相邻两次角速度差 / dt
    double prev_yaw_omega = 0.0, prev_pitch_omega = 0.0;
    // 切板平滑状态: 参考系下平滑后的绝对目标角
    double smooth_yaw = 0.0, smooth_pitch = 0.0;
    bool smooth_initialized = false;
    bool switching = false;   // 正在切板平滑过渡(期间禁止开火)
    // 每 N 帧主动 reset EKF 的帧计数器
    uint64_t ekf_frame_count = 0;

    cv::Mat frame, work_bgr;
    double timestamp = 0.0;
    int cur_slot = -1;             // 当前 frame 位于哪个 pinned 槽(-1=非 pinned)
    uint64_t seen_seq = 0;
    int frames_done = 0;
    double fps_time = program_start;
    int frame_count = 0;
    double fps_value = 0.0;

    // 分项耗时统计(0.5s 窗口)
    struct Breakdown {
        double detect = 0, refine = 0, pnp = 0, ekf = 0, aim = 0;
        double draw = 0, publish = 0, other = 0;
        int n = 0;
        int nbox = 0;   // 本窗口 refine 的框数(检测框数)总和
    } prof;
    auto tick = [] { return std::chrono::steady_clock::now(); };
    auto ms_since = [](std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    double loop_ms_sum = 0.0;       // 每帧真实墙钟累加(0.5s 窗口, 看单帧总成本)
    uint64_t last_cap_done = 0;     // 上个统计窗口的取流帧数(算相机实际送帧 fps)

    int det_slot = -1;             // 检测器正在使用的 pinned 槽(collect 完成/失败后释放)
    auto release_det_slot = [&]() {
        if (det_slot >= 0) {
            slot_busy[det_slot].store(false, std::memory_order_release);
            det_slot = -1;
        }
    };
    auto try_collect = [&]() -> bool {
        if (!det_inflight) return false;
        std::vector<BoxWithCorners> out;
        if (!detector.collect_ready(out)) return false;
        det_inflight = false;
        release_det_slot();
        det_result = std::move(out);
        det_result_valid = true;
        det_q.push_back(static_cast<float>(ms_since(det_submit_t)));
        return true;
    };

    while (!g_shutdown.load()) {
        // —— 先非阻塞收一次 GPU 结果(大概率上一轮 CPU 段跑完时就已经收过了) ——
        try_collect();

        // —— 能提早就尽早提交当前帧: GPU 在等取流线程的 33ms 里也在算, 下一轮开头直接收 ——
        //   pinned 槽直接 cudaMemcpy2DAsync 进检测器(零拷贝); 提交后该槽标 busy,
        //   取流线程在 collect 收回前不会覆盖它。
        auto try_submit = [&](const cv::Mat& img, int slot) {
            if (!det_inflight && detector.ready() && !img.empty()) {
                det_submit_t = tick();
                bool ok = false;
                if (slot >= 0 && pin_ok) {
                    slot_busy[slot].store(true, std::memory_order_release);
                    ok = detector.submit_raw(pin_buf[slot], pin_w, pin_h,
                                             (size_t)pin_w * 3);
                } else {
                    ok = detector.submit(img);
                }
                if (ok) {
                    det_inflight = true;
                    det_slot = slot;
                } else if (slot >= 0) {
                    slot_busy[slot].store(false, std::memory_order_release);
                }
            }
        };

        // —— 等取流线程给到新帧(最多等 50ms) ——
        //   等待期间 GPU 仍在算; 被新帧唤醒时如果忙且结果槽空着, 最多再等 ~2ms 让本次收集完成
        {
            std::unique_lock<std::mutex> lk(cap_mtx);
            cap_cv.wait_for(lk, std::chrono::milliseconds(50),
                            [&] { return cap_seq != seen_seq || g_shutdown.load(); });
            if (cap_seq == seen_seq) continue;
            if (det_inflight && !det_result_valid) {
                lk.unlock();
                for (int i = 0; i < 200 && det_inflight && !g_shutdown.load(); ++i) {
                    if (try_collect()) break;
                    std::this_thread::sleep_for(std::chrono::microseconds(100));
                }
                lk.lock();
            }
            if (cap_seq == seen_seq) continue;
            seen_seq = cap_seq;
            frame = cap_latest.frame;
            timestamp = cap_latest.timestamp;
            cur_slot = cap_latest.slot;
        }
        if (frame.empty()) continue;
        const auto t_frame_begin = tick();

        // —— IMU 轮询(每帧，不管有没有检测) ——
        Mat3 rot_to_ref;
        Vec3 trans_to_ref;
        bool use_ref = false;
        bool imu_ready = !cfg.use_imu;
        bool imu_fresh = false;
        if (imu_ok) {
            // 注意: read_quaternion() 内部才会 poll() 串口, 否则第一帧永远 STALE
            auto qf = imu.read_quaternion();
            imu_fresh = imu.is_fresh(cfg.imu_fresh_max_age);
            if (qf.valid && imu_fresh) {
                latest_quat = qf.q;
                has_quat = true;
                imu_ready = true;
                if (imu.ref_id_changed()) {
                    std::fprintf(stderr, "\n[IMU] 姿态参考重建, yaw 零点已变 -> 重置 tracker\n");
                    tracker.reset();
                }
                if (has_extrinsic) {
                    imu_transform_to_ref(qf.q, R_cam2chip, t_cam2chip, rot_to_ref, trans_to_ref);
                    use_ref = true;
                }
            }
        }

        // —— 检测(TensorRT 异步) ——
        //   dets 是本轮要 refine/PnP 的框: 优先用上一轮已 collect 出来的 det_result;
        //   没有(首帧/卡顿)就当场同步补一次。下方 try_submit 再把当前帧交给 GPU 后台算。
        std::vector<BoxWithCorners> dets;
        if (det_result_valid) {
            dets = std::move(det_result);
            det_result_valid = false;
        } else {
            // 上一轮结果没来得及收回(只在第一帧/极端卡顿时发生): 现场同步等这次检测
            auto t0 = tick();
            if (detector.ready()) {
                if (!det_inflight) {
                    // 当前帧还没提交成功(首帧 submit 前就到这里): 同步算当前帧
                    dets = detector.detect(frame);
                } else {
                    while (!try_collect() && det_inflight && !g_shutdown.load())
                        std::this_thread::sleep_for(std::chrono::microseconds(100));
                    if (det_result_valid) {
                        dets = std::move(det_result);
                        det_result_valid = false;
                    }
                }
            }
            prof.detect += ms_since(t0);
        }
        // 提交当前帧给 GPU(异步, 不等结果): 推理与下面整段 CPU 链路重叠
        try_submit(frame, cur_slot);

        // —— 角点细化(线程池按框并行) + PnP(181 朝向分段并行) ——
        std::vector<Detection> detections;
        std::vector<bool> det_ok;
        std::vector<RefineInfo> refine_infos;
        std::vector<std::vector<cv::Point2f>> refined_corners;
        detections.reserve(dets.size());
        det_ok.reserve(dets.size());
        refine_infos.reserve(dets.size());
        refined_corners.reserve(dets.size());

        // 1) 组装 refine 请求(批量, 按框并行)
        std::vector<RefineRequest> rreqs;
        rreqs.reserve(dets.size());
        for (auto& d : dets) {
            RefineRequest rq;
            rq.box = d.box;
            rq.corners.assign(d.corners.begin(), d.corners.end());
            rreqs.push_back(std::move(rq));
        }
        std::vector<RefineResult> rres;
        if (cfg.refine_mode >= 1 && !rreqs.empty()) {
            auto tr = tick();
            if (cfg.refine_gpu) {
                refine_batch_gpu(frame, rreqs, rres, &pool);
            } else {
                refine_batch(frame, rreqs, rres, &pool);
            }
            prof.refine += ms_since(tr);
            prof.nbox += static_cast<int>(rreqs.size());
        } else {
            rres.resize(rreqs.size());
            for (size_t i = 0; i < rreqs.size(); ++i) {
                rres[i].corners = rreqs[i].corners;
                rres[i].info.method = "off";
            }
        }
        for (size_t i = 0; i < rres.size(); ++i) {
            refine_infos.push_back(rres[i].info);
            refined_corners.push_back(rres[i].corners);
        }

        // 1.5) 角点时域低通滤波(抑制 YOLO 检测框帧间跳变, 在 PnP 之前)
        //   对每个框按 box 中心最近邻关联上一帧, 匹配上的 4 个角点做指数平滑。
        if (cfg.corner_smooth_alpha > 0.0 && !dets.empty()) {
            const double alpha = std::max(0.0, std::min(1.0, cfg.corner_smooth_alpha));
            // 本帧每个框的中心
            std::vector<double> cur_cx(dets.size()), cur_cy(dets.size());
            for (size_t i = 0; i < dets.size(); ++i) {
                cur_cx[i] = (dets[i].box[0] + dets[i].box[2]) * 0.5;
                cur_cy[i] = (dets[i].box[1] + dets[i].box[3]) * 0.5;
            }
            std::vector<CornerTrack> next_tracks;
            next_tracks.reserve(dets.size());
            std::vector<bool> used(dets.size(), false);
            // 贪心最近邻: 每个上一帧 track 找最近的未用当前框
            for (const auto& tr : corner_tracks) {
                if (!tr.valid) continue;
                int best = -1;
                double best_d2 = 1e30;
                for (size_t i = 0; i < dets.size(); ++i) {
                    if (used[i]) continue;
                    double dx = cur_cx[i] - tr.cx, dy = cur_cy[i] - tr.cy;
                    double d2 = dx * dx + dy * dy;
                    if (d2 < best_d2) { best_d2 = d2; best = (int)i; }
                }
                if (best >= 0) {
                    double jump = std::sqrt(best_d2);
                    if (jump <= cfg.corner_jump_px) {
                        used[best] = true;
                        CornerTrack nt;
                        nt.cx = cur_cx[best];
                        nt.cy = cur_cy[best];
                        nt.valid = true;
                        // 4 角点指数平滑
                        if (refined_corners[best].size() == 4) {
                            for (int k = 0; k < 4; ++k) {
                                float sx = alpha * refined_corners[best][k].x + (1.0f - alpha) * tr.corners[k].x;
                                float sy = alpha * refined_corners[best][k].y + (1.0f - alpha) * tr.corners[k].y;
                                nt.corners[k] = cv::Point2f(sx, sy);
                            }
                            refined_corners[best] = std::vector<cv::Point2f>(nt.corners.begin(), nt.corners.end());
                        } else {
                            for (int k = 0; k < 4; ++k) nt.corners[k] = tr.corners[k];
                        }
                        next_tracks.push_back(nt);
                    }
                    // jump 超过阈值: 视为新目标, 下面统一按新目标初始化
                }
            }
            // 未匹配的当前框(新目标) -> 直接以当前角点初始化 track
            for (size_t i = 0; i < dets.size(); ++i) {
                if (used[i]) continue;
                CornerTrack nt;
                nt.cx = cur_cx[i];
                nt.cy = cur_cy[i];
                nt.valid = true;
                if (refined_corners[i].size() == 4) {
                    for (int k = 0; k < 4; ++k) nt.corners[k] = refined_corners[i][k];
                } else {
                    for (int k = 0; k < 4; ++k) nt.corners[k] = cv::Point2f(0, 0);
                }
                next_tracks.push_back(nt);
            }
            corner_tracks = std::move(next_tracks);
        }

        // 2) PnP: 单框枚举 0.7ms(实测 NX 上并行反而 1.9ms -> 默认串行, 见 solve_pnp.cpp)
        //    多框时在 refined_corners 之间串行即可; 若将来要并行, 打开 pnp_set_parallel_enabled
        auto tp = tick();
        for (size_t i = 0; i < refined_corners.size(); ++i) {
            const auto& corners = refined_corners[i];
            Detection det;
            bool ok = false;
            if (use_ref) {
                ok = build_detection(corners, &rot_to_ref, &trans_to_ref, det);
            } else if (!cfg.use_imu) {
                ok = build_detection(corners, nullptr, nullptr, det);
            } else {
                ok = false;   // IMU 存在但 stale: 不喂参考系 EKF
            }
            det_ok.push_back(ok);
            if (ok && imu_ready) detections.push_back(det);
        }
        prof.pnp += ms_since(tp);

        // —— EKF 更新 ——
        auto te = tick();
        // 每 N 帧主动 reset EKF: 防止慢变量 plate_dz/plate_da 长时间不重置导致学歪。
        // 只重置 EKF 状态(慢变量+状态), 不碰其它逻辑; 下一帧用当前检测重新初始化。
        if (cfg.ekf_reset_every_n > 0) {
            ++ekf_frame_count;
            if (ekf_frame_count >= static_cast<uint64_t>(cfg.ekf_reset_every_n)) {
                tracker.reset();
                ekf_frame_count = 0;
            }
        }
        const TrackResult* track_raw = tracker.update(timestamp, detections);
        prof.ekf += ms_since(te);

        TrackResult track_local;
        const TrackResult* track = nullptr;
        if (track_raw && use_ref) {
            track_local = *track_raw;
            track_local.rotation_to_ref = rot_to_ref;
            track_local.translation_to_ref = trans_to_ref;
            track_local.has_ref = true;
            track = &track_local;
        } else if (track_raw && !cfg.use_imu) {
            track_local = *track_raw;
            track = &track_local;
        }

        // —— 瞄准 + 开火 + 串口下发 ——
        auto ta = tick();
        std::string angle_tx_status = "TX --";
        Aim aim_for_hud;
        bool has_aim = false;
        TrackResult aim_track;
        double fly_time_s = 0.0;
        if (track) {
            aim_track = *track;
            const int aim_id = aim_track.matched_id;
            // 飞行时间外推: 只读 EKF 状态把瞄准板推到弹丸到达时刻, 不改 tracker。
            if (aim_id >= 0 && aim_id < ARMOR_NUM &&
                cfg.bullet_v0_mps > 0.0 && cfg.aim_lead_scale > 0.0) {
                Vec3 predicted = aim_track.plates[aim_id].t;
                for (int it = 0; it < 4; ++it) {
                    const double d = std::hypot(predicted[0], predicted[1]);
                    const double h = -predicted[2];
                    double pitch = 0.0, fly = 0.0;
                    if (!solve_gravity_ballistic(d, h, cfg.bullet_v0_mps, cfg.gravity_mps2,
                                                 pitch, fly))
                        break;
                    fly_time_s = fly;
                    // 提前量 = 弹丸飞行时间×缩放 + 固定系统延迟补偿(latency_ms)
                    // latency_ms 补偿检测→下发→云台响应等整条链路的固定延迟。
                    const double lead = std::min(0.8, fly * cfg.aim_lead_scale) +
                                        cfg.latency_ms / 1000.0;
                    const Vec3 next = tracker.predict_armor_position(aim_id, lead);
                    if (!std::isfinite(next[0]) || !std::isfinite(next[1]) ||
                        !std::isfinite(next[2]))
                        break;
                    predicted = next;
                    aim_track.plates[aim_id].t = next;
                }
            }
            aim_for_hud = aim_from_result(aim_track, -1, cfg.bullet_v0_mps, cfg.gravity_mps2);
            has_aim = true;
        }
        if (track && has_quat && imu_ok && imu.is_fresh(cfg.imu_fresh_max_age)) {
            double yaw_delta, pitch_delta, range_used = 0.0;
            const double frame_age = std::max(0.0, monotonic_seconds() - timestamp);
            if (angle_delta_from_imu_reference(aim_track, latest_quat, -1, yaw_delta, pitch_delta,
                                               cfg.bullet_v0_mps, cfg.gravity_mps2)) {
                // —— 切板平滑: 一块板转到两块板时 matched_id 跳变, yaw_delta 会突变 ~90° ——
                //   对下发增量做限速平滑, 过渡期间 switching=true 禁止开火, 避免云台"抽一下"。
                if (cfg.aim_switch_slew_deg_s > 0.0) {
                    if (!smooth_initialized) {
                        smooth_yaw = yaw_delta;
                        smooth_pitch = pitch_delta;
                        smooth_initialized = true;
                        switching = false;
                    } else {
                        double dyaw = wrap_angle(yaw_delta - smooth_yaw);
                        double dpitch = pitch_delta - smooth_pitch;
                        // 每帧最大步长 = 限速(deg/s) * 帧间隔(s); 帧间隔用上次发送到现在的时长, 首帧给默认 0.011s
                        double frame_dt = (prev_delta_time > 0.0) ? (timestamp - prev_delta_time) : 0.011;
                        frame_dt = std::max(1e-3, std::min(0.05, frame_dt));
                        double max_step = cfg.aim_switch_slew_deg_s * DEG2RAD * frame_dt;
                        bool is_switch = std::abs(dyaw) > cfg.aim_switch_thresh_deg * DEG2RAD ||
                                         std::abs(dpitch) > cfg.aim_switch_thresh_deg * DEG2RAD;
                        if (is_switch) {
                            double step_yaw = std::max(-max_step, std::min(max_step, dyaw));
                            double step_pitch = std::max(-max_step, std::min(max_step, dpitch));
                            smooth_yaw = wrap_angle(smooth_yaw + step_yaw);
                            smooth_pitch += step_pitch;
                            switching = std::abs(wrap_angle(yaw_delta - smooth_yaw)) > 1e-3 ||
                                        std::abs(pitch_delta - smooth_pitch) > 1e-3;
                        } else {
                            smooth_yaw = yaw_delta;
                            smooth_pitch = pitch_delta;
                            switching = false;
                        }
                    }
                    yaw_delta = smooth_yaw;
                    pitch_delta = smooth_pitch;
                }
                Aim aim = aim_for_hud;
                range_used = aim_for_hud.distance_m;
                const double obs_age = std::max(0.0, timestamp - tracker.last_measurement_time());
                const bool target_fresh = obs_age < cfg.target_lost_s;
                double shooter_current_yaw = 0.0, shooter_current_pitch = 0.0;
                imu_forward_angles(latest_quat, shooter_current_yaw, shooter_current_pitch);
                const double shooter_command_yaw = wrap_angle(shooter_current_yaw + yaw_delta);
                const bool shooter_ok = cfg.shooter_auto_fire &&
                    shooter_gate.update(shooter_current_yaw, shooter_command_yaw,
                                        aim.distance_m, aim.valid);
                // ?? Shooter ??????? + ???? + aim valid?? 8/6 ??
                bool should_fire = shooter_ok;
                bool fire = should_fire;
                uint32_t ts_ms = static_cast<uint32_t>(
                    std::max(0.0, (timestamp - program_start) * 1000.0));
                double yaw_omega = 0.0, pitch_omega = 0.0;
                if (prev_delta_time > 0.0) {
                    double dt = timestamp - prev_delta_time;
                    if (dt > 1e-4) {
                        yaw_omega = wrap_angle(yaw_delta - prev_yaw_delta) / dt;
                        pitch_omega = (pitch_delta - prev_pitch_delta) / dt;
                    }
                }
                // 角加速度 = 角速度差分 / dt
                double yaw_accel = 0.0, pitch_accel = 0.0;
                if (prev_delta_time > 0.0) {
                    double dt = timestamp - prev_delta_time;
                    if (dt > 1e-4) {
                        yaw_accel = (yaw_omega - prev_yaw_omega) / dt;
                        pitch_accel = (pitch_omega - prev_pitch_omega) / dt;
                    }
                }
                prev_yaw_delta = yaw_delta;
                prev_pitch_delta = pitch_delta;
                prev_yaw_omega = yaw_omega;
                prev_pitch_omega = pitch_omega;
                prev_delta_time = timestamp;
                bool sent = imu.send_angle_delta(yaw_delta, pitch_delta,
                                                 yaw_accel, pitch_accel,
                                                 yaw_omega, pitch_omega, ts_ms, fire);
                char txbuf[128];
                if (sent) {
                    std::snprintf(txbuf, sizeof(txbuf),
                                  "TX yaw %+6.2f pitch %+6.2f deg t=%ums fire=%d fly=%.0fms age=%.0fms rng=%.2fm obs=%.0fms",
                                  yaw_delta * 57.29577951308232,
                                  pitch_delta * 57.29577951308232,
                                  ts_ms, fire ? 1 : 0, fly_time_s * 1000.0, frame_age * 1000.0,
                                  range_used, obs_age * 1000.0);
                    angle_tx_status = txbuf;
                } else {
                    angle_tx_status = "TX ERROR";
                }
            }
        }
        prof.aim += ms_since(ta);

        // ===== 调试可视化 =====
        // 绘图/推流会原地改像素, 而取流线程下一刻可能复用相机缓冲 -> 仅在此处拷一份工作副本。
        // 推流也只在需要时(每 stream_every 帧)才 clone, 平时推流若没客户端也不拷。
        auto tdraw = tick();
        // 推流节流只按 stream_every；不再因为“没有客户端”跳过编码
        const bool do_publish = stream.running() && cfg.stream_every >= 0 &&
                                (cfg.stream_every == 0 || (frames_done % cfg.stream_every) == 0);
        const bool need_draw = (cfg.enable_hud && do_publish) || cfg.show;
        if (need_draw || do_publish) {
            // work_bgr 成员持久存在: 检测阶段它仍持有上一帧缓冲, 这里先复制当前帧像素,
            // 再让 frame 指向它。旧工作缓冲若仍被推流线程引用, cv::Mat 引用计数自动保活。
            frame.copyTo(work_bgr);
            frame = work_bgr;
        }
        // 2026-12: HUD 不在主线程画(1440 上 4 行 putText 要 4ms, 90fps 帧预算 11ms 必超)。
        // 主线程只填一份 HudSnapshot(纯几何+文本, 微秒级), 编码线程在 640 图上画。
        // 处理帧仍是 1440x1080 原图(检测/refine/PnP 不变)。
        HudSnapshot hud;
        if (cfg.enable_hud && (do_publish || cfg.show)) {
            hud.enabled = true;
            hud.src_w = frame.cols; hud.src_h = frame.rows;
            for (size_t i = 0; i < dets.size(); ++i) {
                const auto& d = dets[i];
                HudSnapshot::BoxDraw bd;
                for (int k = 0; k < 4; ++k) bd.box[k] = (float)d.box[k];
                for (int k = 0; k < 4; ++k) bd.kp[k] = d.corners[k];
                const bool accepted = (i < refine_infos.size() && refine_infos[i].accept &&
                                       i < refined_corners.size() && refined_corners[i].size() == 4);
                bd.quad_ok = accepted;
                for (int k = 0; k < 4; ++k)
                    bd.quad[k] = accepted ? refined_corners[i][k] : d.corners[k];
                hud.boxes.push_back(bd);
            }
            for (size_t i = 0; i < refine_infos.size(); ++i) {
                const auto& ri = refine_infos[i];
                if (ri.debug_binary.empty() && ri.debug_binaries[0].empty()) continue;
                HudSnapshot::RefineDebug rd;
                static const int order[4] = {2, 0, 1, 3};  // otsu, adaptive, otsu_inv, canny
                static const char* names[4] = {"adaptive", "otsu_inv", "otsu", "canny"};
                for (int k = 0; k < 4; ++k) {
                    const int lane = order[k];
                    HudSnapshot::RefineCandidateDraw cd;
                    cd.binary = ri.debug_binaries[lane];
                    if (ri.debug_quad_valid[lane]) {
                        cd.has_quad = true;
                        for (int q = 0; q < 4; ++q) cd.quad[q] = ri.debug_quads[lane][q];
                    }
                    char lab[64];
                    if (ri.debug_quad_valid[lane]) {
                        std::snprintf(lab, sizeof(lab), "%s %.0fx%.0f", names[lane],
                                      ri.debug_rect_w[lane], ri.debug_rect_h[lane]);
                    } else {
                        std::snprintf(lab, sizeof(lab), "%s --", names[lane]);
                    }
                    cd.label = lab;
                    rd.candidates.push_back(cd);
                }
                HudSnapshot::RefineCandidateDraw sel;
                sel.binary = ri.debug_binary;
                sel.selected = true;
                if (!ri.debug_binary.empty()) {
                    sel.has_quad = true;
                    double sw = 0.0, sh = 0.0;
                    for (int q = 0; q < 4; ++q) sel.quad[q] = ri.debug_quad[q];
                    sw = std::hypot(sel.quad[1].x - sel.quad[0].x, sel.quad[1].y - sel.quad[0].y);
                    sh = std::hypot(sel.quad[2].x - sel.quad[1].x, sel.quad[2].y - sel.quad[1].y);
                    char lab[64];
                    std::snprintf(lab, sizeof(lab), "SEL %s %.0fx%.0f", ri.method.c_str(), sw, sh);
                    sel.label = lab;
                } else {
                    sel.label = "SEL none";
                }
                rd.candidates.push_back(sel);
                hud.refine_debug.push_back(rd);
            }
            // 装甲板投影点(与之前 HUD 里画的一样)
            if (track) {
                const Mat3& Rt = track->rotation_to_ref;
                const Vec3& tt = track->translation_to_ref;
                const Intrinsics& intr = Intrinsics::instance();
                cv::Mat Kcv(3, 3, CV_64F), Dcv(1, 5, CV_64F);
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c) Kcv.at<double>(r, c) = intr.K(r, c);
                for (int i = 0; i < 5; ++i) Dcv.at<double>(0, i) = intr.D[i];
                const auto& op = object_points();
                cv::Mat obj(4, 1, CV_64FC3);
                for (int i = 0; i < 4; ++i)
                    obj.at<cv::Vec3d>(i, 0) = cv::Vec3d(op[i][0], op[i][1], op[i][2]);
                for (int p = 0; p < ARMOR_NUM; ++p) {
                    Mat3 R = Rt.transpose() * track->plates[p].R;
                    Vec3 T = Rt.transpose() * (track->plates[p].t - tt);
                    Mat3 Rc;
                    Rc.row(0) = R.row(1);
                    Rc.row(1) = R.row(2);
                    Rc.row(2) = R.row(0);
                    Vec3 Tc(T[1], T[2], T[0]);
                    if (Tc[2] <= 0.0) continue;
                    if (!Rc.allFinite() || !Tc.allFinite()) continue;
                    cv::Mat Rcv(3, 3, CV_64F);
                    for (int r = 0; r < 3; ++r)
                        for (int c = 0; c < 3; ++c) Rcv.at<double>(r, c) = Rc(r, c);
                    cv::Mat rvec;
                    cv::Rodrigues(Rcv, rvec);
                    cv::Mat tvec(3, 1, CV_64F);
                    for (int i = 0; i < 3; ++i) tvec.at<double>(i, 0) = Tc[i];
                    std::vector<cv::Point2d> proj;
                    cv::projectPoints(obj, rvec, tvec, Kcv, Dcv, proj);
                    if (proj.size() != 4) continue;
                    bool ok = true;
                    for (size_t k = 0; k < 4; ++k)
                        if (!std::isfinite(proj[k].x) || !std::isfinite(proj[k].y)) { ok = false; break; }
                    if (!ok) continue;
                    HudSnapshot::PlateDraw pd;
                    for (int k = 0; k < 4; ++k)
                        pd.quad[k] = cv::Point2f((float)proj[k].x, (float)proj[k].y);
                    pd.is_matched = (p == track->matched_id);
                    hud.plates.push_back(pd);
                }
            }
            // HUD 文本行(与原 HUD 内容相同)
            char buf[256];
            std::string imu_status = "imu off";
            if (imu_ok) {
                char ib[64];
                if (imu_fresh)
                    std::snprintf(ib, sizeof(ib), "imu LIVE ok:%llu",
                                  (unsigned long long)imu.good_frames());
                else
                    std::snprintf(ib, sizeof(ib), "imu STALE(crcErr:%llu)",
                                  (unsigned long long)imu.bad_crc());
                imu_status = ib;
            }
            std::snprintf(buf, sizeof(buf), "FPS %5.1f  refine %s  filter on  %s",
                          fps_value, cfg.refine_mode >= 1 ? "on" : "off", imu_status.c_str());
            hud.lines.emplace_back(buf);
                        hud.lines.emplace_back("refine gate: cost<=0.70 area .25-2.5 shift<=.35");
            for (size_t i = 0; i < dets.size(); ++i) {
                bool ok = (i < det_ok.size() && det_ok[i]);
                const auto& d = dets[i];
                double cx = (d.box[0] + d.box[2]) * 0.5, cy = (d.box[1] + d.box[3]) * 0.5;
                const char* cstat = "";
                if (i < refine_infos.size())
                    cstat = refine_infos[i].accept ? "OK" : "--";
                std::snprintf(buf, sizeof(buf),
                              "#%zu box[%.0f %.0f %.0f %.0f] c=(%.0f,%.0f) %s pnp %s",
                              i, d.box[0], d.box[1], d.box[2], d.box[3], cx, cy, cstat,
                              ok ? "yes" : "no");
                hud.lines.emplace_back(buf);
                if (i < refine_infos.size()) {
                    const auto& ri = refine_infos[i];
                    std::snprintf(buf, sizeof(buf),
                                  "#%zu rf %s c=%.2f a=%.2f s=%.2f %s",
                                  i, ri.method.c_str(), ri.cost, ri.area_ratio,
                                  ri.shift_ratio, ri.accept ? "OK" : "NO");
                    hud.lines.emplace_back(buf);
                }
            }
            for (size_t i = 0; i < detections.size(); ++i) {
                const Detection& dd = detections[i];
                std::snprintf(buf, sizeof(buf),
                              "3D X %+.2f Y %+.2f Z %+.2f yaw %+.1f err %.2f",
                              dd.position[0], dd.position[1], dd.position[2],
                              dd.yaw * 57.29577951308232, dd.error_px);
                hud.lines.emplace_back(buf);
                break;
            }
            if (track && has_aim) {
                std::snprintf(buf, sizeof(buf),
                              "aim yaw %+.2f pitch %+.2f %s",
                              aim_for_hud.yaw_deg, aim_for_hud.pitch_deg,
                              aim_for_hud.trusted ? "trusted" : "weak");
                hud.lines.emplace_back(buf);
            }
            hud.lines.emplace_back(angle_tx_status.c_str());
        }
        prof.draw += ms_since(tdraw);

        // HTTP 推流(可选): 每 stream_every 帧推一帧
        auto tpub = tick();
        if (do_publish) stream.publish(frame, hud);   // 推流: Mat 头浅拷贝 + HUD 快照(编码线程画)
        prof.publish += ms_since(tpub);

        if (cfg.show) {
            cv::imshow("armor vision", frame);
            if (cv::waitKey(1) == 'q') break;
        }

        prof.other += ms_since(t_frame_begin) - prof.detect - prof.refine - prof.pnp -
            prof.ekf - prof.aim - prof.draw - prof.publish;
        loop_ms_sum += ms_since(t_frame_begin);
        prof.n++;

        frames_done++;
        frame_count++;
        double now = monotonic_seconds();
        if (now - fps_time >= 0.5) {
            fps_value = frame_count / (now - fps_time);
            const double window_s = now - fps_time;
            const double cam_fps = (cap_done - last_cap_done) / window_s;
            last_cap_done = cap_done;
            const double loop_avg = prof.n > 0 ? loop_ms_sum / prof.n : 0.0;
            frame_count = 0;
            fps_time = now;
            loop_ms_sum = 0.0;
            const double n = prof.n > 0 ? prof.n : 1;
            // det 一栏: 异步流水下 = 提交→收回 的墙钟(含与 CPU 段的重叠), 反映这条路能不能跟上 30fps
            float det_avg = 0.0f;
            if (!det_q.empty()) {
                float sum = 0.0f;
                for (float v : det_q) sum += v;
                det_avg = sum / static_cast<float>(det_q.size());
            }
            std::fprintf(stderr,
                "\r[FPS] %.1f cam=%.1f | loop %.1fms det %.1f refine %.1f pnp %.1f ekf %.1f aim %.1f "
                "draw %.1f pub %.1f | boxes %.1f | imu=%s good=%llu bad=%llu frames=%d",
                fps_value, cam_fps, loop_avg, det_avg, prof.refine / n, prof.pnp / n,
                prof.ekf / n, prof.aim / n, prof.draw / n, prof.publish / n,
                prof.n > 0 ? static_cast<double>(prof.nbox) / prof.n : 0.0,
                imu_ok && imu.is_fresh(cfg.imu_fresh_max_age) ? "LIVE" : "STALE",
                (unsigned long long)imu.good_frames(),
                (unsigned long long)imu.bad_crc(), frames_done);
            std::fflush(stderr);
            det_q.clear();
            prof = Breakdown{};
        }

        // 循环末尾再收一次: 本轮 CPU 段跑完时 GPU 大概率已算完
        try_collect();

        if (cfg.max_frames > 0 && frames_done >= cfg.max_frames) break;
    }

    cap_stop.store(true);
    g_shutdown.store(true);
    cap_cv.notify_all();
    if (capture_thread.joinable()) capture_thread.join();
    // 收尾: 释放 pinned 缓冲与槽标记(先保证检测器不再读)
    release_det_slot();
    if (det_inflight) { std::vector<BoxWithCorners> tmp; detector.collect_ready(tmp); det_inflight = false; }
    if (pin_buf[0]) { cudaFreeHost(pin_buf[0]); pin_buf[0] = nullptr; }
    if (pin_buf[1]) { cudaFreeHost(pin_buf[1]); pin_buf[1] = nullptr; }
    stream.close();
    camera.close();
    std::fprintf(stderr, "\n[exit] 视觉程序结束%s\n", g_shutdown.load() ? " (signal)" : "");
    return 0;
}
