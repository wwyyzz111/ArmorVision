#pragma once
// ============================================================================
//  stream.h —— HTTP MJPEG 推流 (对应 Python stream_server.py)
//
//  用法:
//      StreamServer s;
//      if (s.start(8080)) ...
//      s.publish(frame);      // 主循环每帧调用, 非阻塞
//
//  接口:
//      GET /         -> 简单网页 (<img src=/stream>)
//      GET /stream   -> multipart/x-mixed-replace 连续 JPEG
//
//  2026-12: HUD 从主循环挪到编码线程再画 —— 主循环要保 90fps(11ms 帧预算),
//  而 putText 在 1440x1080 上几行进主线程就要 4ms, 必超预算。推流本来就缩到
//  640 宽, 就在 640 图上画 HUD(文字更清晰, 耗时 <1ms 且不占主线程)。
//  处理帧仍是 1440x1080 原图(检测/refine/PnP 不变)。
// ============================================================================

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <opencv2/core.hpp>
#include <string>
#include <thread>
#include <vector>

namespace armor {

// 主线程每帧填一份 HUD 快照(纯几何+文本, 微秒级), 编码线程负责画
struct HudSnapshot {
    bool    enabled = false;
    int     src_w = 0, src_h = 0;              // 原图尺寸(坐标换算用)
    std::vector<std::string> lines;            // 文本行(自上而下)

    struct RefineCandidateDraw {
        cv::Mat binary;                 // candidate binary ROI
        std::string label;              // method + WxH or selected
        cv::Point2f quad[4]{};          // minAreaRect in binary ROI coords
        bool has_quad = false;
        bool selected = false;
    };
    struct RefineDebug {
        std::vector<RefineCandidateDraw> candidates; // 4 methods + selected
    };
    std::vector<RefineDebug> refine_debug;
    struct BoxDraw {
        float box[4] = {0, 0, 0, 0};           // xyxy(原图坐标)
        cv::Point2f kp[4]{};                   // YOLO 角点(原图坐标)
        cv::Point2f quad[4]{};                 // refine 四边形(原图坐标)
        bool quad_ok = false;
    };
    std::vector<BoxDraw> boxes;
    struct DotDraw { float x = 0, y = 0; };
    std::vector<DotDraw> dots;                 // 装甲板投影点(原图坐标)
    struct PlateDraw {
        cv::Point2f quad[4]{};                 // EKF 四块装甲板预测框角点(原图坐标)
        bool is_matched = false;               // 是否当前瞄准板(matched_id), 画黄色
    };
    std::vector<PlateDraw> plates;             // EKF 四块装甲板预测框
};

class StreamServer {
public:
    StreamServer() = default;
    ~StreamServer();

    // 启动 HTTP 服务器(后台线程), 成功返回 true
    bool start(int port, int max_width = 640, int quality = 60);

    // 提交一帧(BGR)。非阻塞: 只是拷贝引用并唤醒编码线程。
    void publish(const cv::Mat& bgr);

    // 提交一帧 + HUD 快照(由编码线程在缩放后的图上画, 不动主线程)
    void publish(const cv::Mat& bgr, const HudSnapshot& hud);

    // 停止服务(关闭监听、结束线程)
    void close();

    bool running() const { return running_.load(); }
    // 当前在线客户端数(编码不再按 0 客户端跳过, 仅用于状态查询)
    bool has_clients() const { return client_count_.load() > 0; }

private:
    void accept_loop();
    void encode_loop();
    void serve_client(int fd);
    std::vector<uchar> encode(const cv::Mat& bgr, const HudSnapshot* hud = nullptr);

    int listen_fd_ = -1;
    int port_ = 0;
    int max_width_ = 640;
    int quality_ = 60;

    std::atomic<bool> running_{false};
    std::atomic<bool> stop_{false};
    std::atomic<int> client_count_{0};   // 在线观看客户端数(0=不编码, 省 CPU)

    std::thread accept_thread_;
    std::thread encode_thread_;

    // publish -> encode
    std::mutex mtx_;
    std::condition_variable cv_;
    cv::Mat pending_;
    bool has_pending_ = false;
    HudSnapshot pending_hud_;            // 与 pending_ 配套的 HUD 快照

    // encode -> clients
    std::mutex frame_mtx_;
    std::condition_variable frame_cv_;
    std::vector<uchar> jpeg_;
    uint64_t frame_seq_ = 0;
};

}  // namespace armor
