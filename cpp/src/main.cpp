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

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>

#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <atomic>
#include <csignal>
#include <thread>
#include <chrono>
#include <fstream>
#include <sstream>
#include <cmath>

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
    AppConfig cfg;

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
    if (!detector.init(dcfg)) {
        std::fprintf(stderr, "[FATAL] 检测器初始化失败\n");
        return 1;
    }
    detector.warmup();

    // 4. 跟踪器
    ArmorTracker tracker;
    FireArbiter fire_arbiter;

    // 5. 串口(IMU)
    ImuReceiver imu;
    bool imu_ok = false;
    if (cfg.use_imu) {
        imu_ok = imu.open(cfg.serial_port, cfg.serial_baud);
    }

    // 6. 相机(海康 MV-CS016-10UC, 有 MVS SDK 用 SDK, 否则 OpenCV 兜底)
    CameraParams cam_params;
    HikCamera camera(cam_params);
    if (!camera.open()) {
        std::fprintf(stderr, "[FATAL] 相机打开失败\n");
        return 1;
    }

    std::fprintf(stderr, "[init] 视觉管线就绪\n");

    // 6.5 HTTP MJPEG 推流(可选)
    StreamServer stream;
    if (cfg.stream_port > 0) {
        if (stream.start(cfg.stream_port)) {
            std::fprintf(stderr, "[stream] http://0.0.0.0:%d/  (/stream)\n", cfg.stream_port);
        } else {
            std::fprintf(stderr, "[stream] 启动失败: 端口 %d 可能被占\n", cfg.stream_port);
        }
    }

    // 7. 主循环
    double program_start = monotonic_seconds();
    cv::Mat frame;
    double timestamp;
    int frames_done = 0;
    double fps_time = program_start;
    int frame_count = 0;
    double fps_value = 0;

    // 用于角度增量
    std::array<double, 4> latest_quat{1,0,0,0};
    bool has_quat = false;

    // yaw/pitch 角速度(rad/s) = 相邻两次发送的角度增量差 / dt
    double prev_yaw_delta = 0.0, prev_pitch_delta = 0.0;
    double prev_delta_time = -1.0;

    // —— 分段耗时统计(每 60 帧打印一次) ——
    double tm_read_sum = 0, tm_sub_sum = 0, tm_det_sum = 0, tm_rp_sum = 0, tm_ekf_sum = 0, tm_loop_sum = 0;
    int tm_n = 0;
    // 异步流水线(双缓冲): 上一帧提交到的槽位 / 时间戳 / 帧
    int prev_slot = -1;
    double prev_ts = 0.0;
    cv::Mat prev_frame;

    while (!g_shutdown.load()) {
        const auto t_loop0 = std::chrono::steady_clock::now();
        cv::Mat cur_frame;
        double cur_ts = 0.0;
        const auto t_read0 = std::chrono::steady_clock::now();
        bool cam_ok = camera.read(cur_frame, cur_ts);
        const double read_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_read0).count();
        if (!cam_ok || cur_frame.empty()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            continue;
        }
        // 异步提交当前帧 (预处理 + H2D + 推理 + D2H 异步, 不等 GPU) -> 与上一帧相反的槽位
        const int cur_slot = (prev_slot == 0) ? 1 : 0;
        const auto t_sub0 = std::chrono::steady_clock::now();
        detector.submit(cur_frame, cur_slot);
        const double submit_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_sub0).count();
        if (prev_slot < 0) {
            prev_frame = cur_frame;
            prev_ts = cur_ts;
            prev_slot = cur_slot;
            continue;
        }

        // IMU 轮询(每帧，不管有没有检测)
        Mat3 rot_to_ref;
        Vec3 trans_to_ref;
        bool use_ref = false;
        bool imu_ready = !cfg.use_imu;   // 无 IMU 模式恒为"就绪"
        if (imu_ok) {
            // 注意: read_quaternion() 内部才会 poll() 串口。
            // 不能先判 is_fresh 再调用, 否则第一帧永远不 poll -> 永远 STALE。
            auto qf = imu.read_quaternion();
            if (qf.valid && imu.is_fresh(cfg.imu_fresh_max_age)) {
                latest_quat = qf.q;
                has_quat = true;
                imu_ready = true;
                if (imu.ref_id_changed()) {
                    // 对齐 Python: ref_id 变化 = 姿态参考重建, yaw 零点已变,
                    // 旧的历史状态全部失效, 必须重置整车 tracker, 否则模型整体偏移/追不上。
                    std::fprintf(stderr, "[IMU] 姿态参考重建, yaw 零点已变 -> 重置 tracker\n");
                    tracker.reset();
                }
                if (has_extrinsic) {
                    imu_transform_to_ref(qf.q, R_cam2chip, t_cam2chip, rot_to_ref, trans_to_ref);
                    use_ref = true;
                }
            }
        }

        // 取上一帧的结果 (等它的 event 完成 + postprocess); 当前帧这时在 GPU 上算
        const auto t_det0 = std::chrono::steady_clock::now();
        auto dets = detector.collect(prev_slot);
        const double det_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_det0).count();
        // 后面所有处理都用“上一帧”的图和它的时间戳
        frame = prev_frame;
        timestamp = prev_ts;
        prev_frame = cur_frame;
        prev_ts = cur_ts;
        prev_slot = cur_slot;

        // 角点细化(对齐 Python refine_corners) + PnP -> 检测列表
        const auto t_rp0 = std::chrono::steady_clock::now();
        std::vector<Detection> detections;
        std::vector<bool> det_ok;   // 每块板 PnP 是否成功(给 HUD 用)
        std::vector<RefineInfo> refine_infos;
        std::vector<std::vector<cv::Point2f>> refined_corners;
        for (auto& d : dets) {
            Detection det;
            bool ok = false;
            std::vector<cv::Point2f> corners(d.corners.begin(), d.corners.end());
            RefineInfo rinfo;
            std::vector<cv::Point2f> refined = refine_corners(frame, d.box, corners, rinfo);
            refine_infos.push_back(rinfo);
            refined_corners.push_back(refined);
            if (use_ref) {
                ok = build_detection(refined, &rot_to_ref, &trans_to_ref, det);
            } else if (!cfg.use_imu) {
                // 无 IMU 模式: 用相机系坐标(has_ref=false)
                ok = build_detection(refined, nullptr, nullptr, det);
            } else {
                // 关键对齐 Python: IMU 存在但 stale 时, 不把相机系坐标喂给参考系 EKF
                // (两套坐标系混用会整体偏移/追不上)。此时跳过该帧检测, 只做预测。
                ok = false;
            }
            det_ok.push_back(ok);
            if (ok && imu_ready) detections.push_back(det);
        }
        const double rp_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_rp0).count();

        // EKF 更新
        const auto t_ekf0 = std::chrono::steady_clock::now();
        const TrackResult* track_raw = tracker.update(timestamp, detections);
        const double ekf_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_ekf0).count();

        // 对齐 Python: IMU STALE 时内部继续预测，但不输出 track、不发角度。
        // 有 ref 时把 ref 变换标注到 track 副本上，供 aim 使用。
        TrackResult track_local;
        const TrackResult* track = nullptr;
        if (track_raw && use_ref) {
            track_local = *track_raw;
            track_local.rotation_to_ref = rot_to_ref;
            track_local.translation_to_ref = trans_to_ref;
            track_local.has_ref = true;
            track = &track_local;
        } else if (track_raw && !cfg.use_imu) {
            // 无 IMU 模式：直接用相机系 track(has_ref=false)
            track_local = *track_raw;
            track = &track_local;
        }

        // 瞄准 + 开火 + 串口下发
        std::string angle_tx_status = "TX --";
        Aim aim_for_hud;
        bool has_aim = false;
        if (track) {
            aim_for_hud = aim_from_result(*track);
            has_aim = true;
        }
        if (track && has_quat && imu_ok && imu.is_fresh(cfg.imu_fresh_max_age)) {
            double yaw_delta, pitch_delta;
            if (angle_delta_from_imu_reference(*track, latest_quat, -1, yaw_delta, pitch_delta)) {
                Aim aim = aim_for_hud;
                bool should_fire = fire_decision(aim, yaw_delta, pitch_delta);
                bool fire = fire_arbiter.update(should_fire);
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
                prev_yaw_delta = yaw_delta;
                prev_pitch_delta = pitch_delta;
                prev_delta_time = timestamp;
                bool sent = imu.send_angle_delta(yaw_delta, pitch_delta,
                                                 yaw_omega, pitch_omega, ts_ms, fire);
                char txbuf[128];
                if (sent) {
                    std::snprintf(txbuf, sizeof(txbuf),
                                  "TX yaw %+6.2f pitch %+6.2f deg t=%ums fire=%d",
                                  yaw_delta * 57.29577951308232,
                                  pitch_delta * 57.29577951308232,
                                  ts_ms, fire ? 1 : 0);
                    angle_tx_status = txbuf;
                } else {
                    angle_tx_status = "TX ERROR";
                }
            }
        }

        // ===== 调试可视化: 检测框/角点 + EKF 预测 + HUD =====
        {
            for (size_t i = 0; i < dets.size(); ++i) {
                const auto& d = dets[i];
                // Python draw_detection: 细橙框 + 红角点(带编号) + 四边形(绿=通过/黄=未通过)
                cv::rectangle(frame,
                              cv::Point(static_cast<int>(d.box[0]), static_cast<int>(d.box[1])),
                              cv::Point(static_cast<int>(d.box[2]), static_cast<int>(d.box[3])),
                              cv::Scalar(255, 128, 0), 1, cv::LINE_AA);
                for (int k = 0; k < 4; ++k) {
                    cv::Point pt(static_cast<int>(d.corners[k].x),
                                 static_cast<int>(d.corners[k].y));
                    cv::circle(frame, pt, 3, cv::Scalar(0, 0, 255), -1, cv::LINE_AA);
                    char num[8];
                    std::snprintf(num, sizeof(num), "%d", k);
                    cv::putText(frame, num, cv::Point(pt.x + 4, pt.y - 4),
                                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 255), 1,
                                cv::LINE_AA);
                }
                // 四边形: refine 通过 -> 绿色细化四边形; 否则黄色 YOLO 角点四边形
                bool accepted = (i < refine_infos.size() && refine_infos[i].accept &&
                                 i < refined_corners.size() && refined_corners[i].size() == 4);
                std::vector<cv::Point> quad;
                if (accepted) {
                    for (int k = 0; k < 4; ++k)
                        quad.emplace_back(cvRound(refined_corners[i][k].x),
                                          cvRound(refined_corners[i][k].y));
                } else {
                    for (int k = 0; k < 4; ++k)
                        quad.emplace_back(cvRound(d.corners[k].x), cvRound(d.corners[k].y));
                }
                cv::polylines(frame, std::vector<std::vector<cv::Point>>{quad}, true,
                              accepted ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 255, 255),
                              accepted ? 2 : 1, cv::LINE_AA);
            }
            if (track) {
                // ===== 和 Python draw_model / draw_plate 一致 =====
                // 把 EKF 推出的四块装甲板都投回图像(浅紫折线 + 中心实心点),
                // 轴变换与 Python 完全一样:
                //   1) p_cam = R_to_ref^T * (p_ref - t_to_ref)
                //   2) to_camera_rotation: 行重排 [1,2,0]; to_camera_axis: [T1,T2,T0]
                //   3) 4 个装甲板角点 projectPoints + 原点中心点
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
                cv::Mat zero(1, 3, CV_64F);
                zero.at<double>(0, 0) = zero.at<double>(0, 1) = zero.at<double>(0, 2) = 0.0;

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
                    std::vector<cv::Point> pts;
                    pts.reserve(4);
                    for (auto& pt : proj) {
                        if (!std::isfinite(pt.x) || !std::isfinite(pt.y)) { ok = false; break; }
                        pts.emplace_back(cvRound(pt.x), cvRound(pt.y));
                    }
                    if (!ok) continue;
                    // 浅紫 (BGR 255,140,205), 线宽 2, AA
                    cv::polylines(frame, std::vector<std::vector<cv::Point>>{pts},
                                  true, cv::Scalar(255, 140, 205), 2, cv::LINE_AA);

                    std::vector<cv::Point2d> cproj;
                    cv::projectPoints(zero, rvec, tvec, Kcv, Dcv, cproj);
                    if (!cproj.empty() && std::isfinite(cproj[0].x) && std::isfinite(cproj[0].y)) {
                        cv::circle(frame, cv::Point(cvRound(cproj[0].x), cvRound(cproj[0].y)),
                                   6, cv::Scalar(255, 140, 205), -1, cv::LINE_AA);
                    }
                }
            }

            // HUD: 和 Python 的 lines 一致 (黑底粗描边 + 白字, 起点 (12,26), 行距 22)
            std::vector<std::string> lines;
            char buf[256];
            std::string imu_status = "imu off";
            if (imu_ok) {
                char ib[64];
                if (imu.is_fresh(cfg.imu_fresh_max_age))
                    std::snprintf(ib, sizeof(ib), "imu LIVE ok:%llu",
                                  (unsigned long long)imu.good_frames());
                else
                    std::snprintf(ib, sizeof(ib), "imu STALE(crcErr:%llu)",
                                  (unsigned long long)imu.bad_crc());
                imu_status = ib;
            }
            std::snprintf(buf, sizeof(buf), "FPS %5.1f  refine %s  filter %s  %s  %s",
                          fps_value, "on", "on", "auto", imu_status.c_str());
            lines.emplace_back(buf);
            for (size_t i = 0; i < dets.size(); ++i) {
                bool ok = (i < det_ok.size() && det_ok[i]);
                if (i < refine_infos.size()) {
                    const RefineInfo& ri = refine_infos[i];
                    std::snprintf(buf, sizeof(buf),
                                  "#%zu %-8s %s cost %.2f area %.2f shift %.2f pnp %s",
                                  i, ri.method.c_str(), ri.accept ? "OK" : "--",
                                  ri.cost, ri.area_ratio, ri.shift_ratio,
                                  ok ? "yes" : "no");
                } else {
                    std::snprintf(buf, sizeof(buf), "#%zu  pnp %s", i, ok ? "yes" : "no");
                }
                lines.emplace_back(buf);
            }
            if (track) {
                const Plate& mp = track->plates[track->matched_id];
                std::snprintf(buf, sizeof(buf),
                              "id %d  x %+.2f y %+.2f z %+.2f  yaw %+.1f",
                              track->matched_id, mp.t[0], mp.t[1], mp.t[2],
                              tracker.yaw_state() * 57.29577951308232);
                lines.emplace_back(buf);
                {
                    const auto& dz = tracker.plate_dz();
                    std::snprintf(buf, sizeof(buf),
                                  "plate dz %+.3f %+.3f %+.3f %+.3f",
                                  dz[0], dz[1], dz[2], dz[3]);
                    lines.emplace_back(buf);
                }
                {
                    const auto& da = tracker.plate_da();
                    std::snprintf(buf, sizeof(buf),
                                  "plate da %+.1f %+.1f %+.1f %+.1f   r %.3f m",
                                  da[0] * 57.29577951308232, da[1] * 57.29577951308232,
                                  da[2] * 57.29577951308232, da[3] * 57.29577951308232,
                                  tracker.radius());
                    lines.emplace_back(buf);
                }
                if (has_aim) {
                    std::snprintf(buf, sizeof(buf),
                                  "aim yaw %+.2f+-%.2f  pitch %+.2f+-%.2f  %s",
                                  aim_for_hud.yaw_deg, aim_for_hud.yaw_std_deg,
                                  aim_for_hud.pitch_deg, aim_for_hud.pitch_std_deg,
                                  aim_for_hud.trusted ? "trusted" : "weak");
                    lines.emplace_back(buf);
                }
            }
            lines.push_back(angle_tx_status);

            for (size_t i = 0; i < lines.size(); ++i) {
                int y = 26 + static_cast<int>(i) * 22;
                cv::putText(frame, lines[i], cv::Point(12, y),
                            cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 0, 0), 4, cv::LINE_AA);
                cv::putText(frame, lines[i], cv::Point(12, y),
                            cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
            }
        }

        // HTTP 推流(可选): 推当前这帧
        if (stream.running()) stream.publish(frame);

        // 显示(可选)
        if (cfg.show) {
            cv::imshow("armor vision", frame);
            if (cv::waitKey(1) == 'q') break;
        }

        frames_done++;
        frame_count++;
        tm_read_sum += read_ms;
        tm_sub_sum += submit_ms;
        tm_det_sum += det_ms;
        tm_rp_sum += rp_ms;
        tm_ekf_sum += ekf_ms;
        tm_loop_sum += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_loop0).count();
        if (++tm_n >= 60) {
            std::fprintf(stderr,
                "\n[TIME] read %.1f | submit %.1f | collect %.1f | refine+pnp %.1f | ekf %.1f | loop %.1f ms (avg of %d)\n",
                tm_read_sum / tm_n, tm_sub_sum / tm_n, tm_det_sum / tm_n, tm_rp_sum / tm_n,
                tm_ekf_sum / tm_n, tm_loop_sum / tm_n, tm_n);
            tm_read_sum = tm_sub_sum = tm_det_sum = tm_rp_sum = tm_ekf_sum = tm_loop_sum = 0;
            tm_n = 0;
        }
        double now = monotonic_seconds();
        if (now - fps_time >= 0.5) {
            fps_value = frame_count / (now - fps_time);
            frame_count = 0;
            fps_time = now;
            std::fprintf(stderr, "\r[FPS] %.1f  imu=%s good=%llu bad=%llu  frames=%d",
                         fps_value, imu_ok && imu.is_fresh(cfg.imu_fresh_max_age) ? "LIVE" : "STALE",
                         (unsigned long long)imu.good_frames(),
                         (unsigned long long)imu.bad_crc(), frames_done);
            std::fflush(stderr);
        }

        if (cfg.max_frames > 0 && frames_done >= cfg.max_frames) break;
    }

    stream.close();
    camera.close();
    std::fprintf(stderr, "\n[exit] 视觉程序结束%s\n", g_shutdown.load() ? " (signal)" : "");
    return 0;
}
